"""Exposure preflight tests (ADR-0013 §7, R5 Step 6)."""

from __future__ import annotations

import unittest
from pathlib import Path

from research.analysis.exposure_preflight import exposure_preflight
from research.records.frozen_config import load_frozen_config


ROOT = Path(__file__).resolve().parents[1]
GATE = load_frozen_config(ROOT / "research/configs/promotion/exposure_gate_v1.json")
PRIMARY = [
    "mega_abomasnow_ex/seat0",
    "mega_abomasnow_ex/seat1",
    "mega_lucario_ex/seat0",
    "mega_lucario_ex/seat1",
]


def _row(game: str, context: str, opponent: str, seat: int = 0, options: int = 3) -> dict:
    return {
        "game_id": game,
        "context_key": context,
        "seat": seat,
        "options": [{"index": i} for i in range(options)],
        "provenance": {"opponent_policy": opponent},
    }


def _corpus() -> list[dict]:
    """Realistic shape: main dominates, promote is rare, both seats covered."""
    rows = []
    for g in range(20):
        opponent = "mega_abomasnow_ex" if g % 2 else "mega_lucario_ex"
        seat = (g // 2) % 2  # decoupled from opponent: all four strata covered
        game = f"g{g}"
        for _ in range(8):
            rows.append(_row(game, "main", opponent, seat=seat))
        rows.append(_row(game, "choose_prize", opponent, seat=seat))
        if g % 10 == 0:
            rows.append(_row(game, "promote", opponent, seat=seat))
        rows.append(_row(game, "main", opponent, seat=seat, options=1))  # forced
    return rows


class ExposurePreflightTest(unittest.TestCase):
    def test_routing_main_passes_all_floors(self) -> None:
        report = exposure_preflight(_corpus(), {"main", "promote"}, GATE, PRIMARY)
        self.assertFalse(report["holdout_generation_blocked"])
        self.assertGreater(report["decision_share"], 0.8)
        self.assertEqual(report["game_share"], 1.0)

    def test_promote_only_routing_is_blocked(self) -> None:
        report = exposure_preflight(_corpus(), {"promote"}, GATE, PRIMARY)
        self.assertTrue(report["holdout_generation_blocked"])
        self.assertFalse(report["checks"]["min_learned_share_of_nonforced_decisions"])
        self.assertFalse(report["checks"]["min_learned_share_of_games"])
        self.assertLess(report["decision_share"], 0.05)

    def test_never_routed_contexts_are_rejected_outright(self) -> None:
        with self.assertRaisesRegex(ValueError, "never routed"):
            exposure_preflight(_corpus(), {"main", "other"}, GATE, PRIMARY)

    def test_missing_stratum_exposure_blocks(self) -> None:
        rows = [_row(f"g{i}", "main", "mega_lucario_ex") for i in range(10)]
        report = exposure_preflight(rows, {"main"}, GATE, PRIMARY)
        self.assertTrue(report["holdout_generation_blocked"])
        self.assertFalse(report["checks"]["min_decision_exposure_per_primary_stratum"])
        self.assertIsNone(report["per_primary_stratum_share"]["mega_abomasnow_ex/seat0"])

    def test_forced_decisions_are_excluded(self) -> None:
        rows = [_row("g0", "main", "mega_lucario_ex", options=1)]
        with self.assertRaisesRegex(ValueError, "no non-forced"):
            exposure_preflight(rows, {"main"}, GATE, PRIMARY)


if __name__ == "__main__":
    unittest.main()
