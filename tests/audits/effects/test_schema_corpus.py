from __future__ import annotations

import unittest
from unittest.mock import patch

import pokemon_tcg_ai.card_db as card_db_module
import pokemon_tcg_ai.effects.schema as schema_module
from pokemon_tcg_ai.effects.audit import audit_effect_corpus

from tests import ROOT


CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"
DECKS = ROOT / "configs" / "decks"


class EffectSchemaCorpusAuditTest(unittest.TestCase):
    def test_full_corpus_accounts_for_every_effect_row(self) -> None:
        with (
            patch.object(
                card_db_module,
                "compile_effect",
                wraps=card_db_module.compile_effect,
            ) as database_compiler,
            patch.object(
                schema_module,
                "compile_effect",
                wraps=schema_module.compile_effect,
            ) as audit_compiler,
        ):
            report = audit_effect_corpus(CARD_DATA, deck_paths=(DECKS,))

        self.assertEqual(database_compiler.call_count, 1481)
        self.assertEqual(audit_compiler.call_count, 0)
        inventory = report["inventory"]
        statuses = report["coverage"]["status_counts"]

        self.assertEqual(
            sum(statuses.values()),
            inventory["effect_text_rows_total"],
        )
        self.assertEqual(
            report["duplicates"]["conflicting_duplicate_text_groups"],
            0,
        )
        self.assertEqual(
            report["duplicates"]["duplicate_effect_id_groups"],
            0,
        )
        self.assertEqual(report["coverage"]["suspicious_exact_effects"], 0)
        self.assertEqual(statuses.get("schema_error", 0), 0)
        self.assertEqual(
            sum(report["coverage"]["gap_reason_counts"].values()),
            report["coverage"]["effects_not_exact"],
        )
        self.assertNotIn("historical_legacy_comparison", report)
        self.assertEqual(
            report["coverage"]["exact_effects"]
            + report["coverage"]["partial_effects"]
            + report["coverage"]["fully_opaque_effects"]
            + statuses.get("schema_error", 0),
            inventory["effect_text_rows_total"],
        )
        self.assertEqual(
            report["deck_inventory"]["card_ids_missing_from_card_corpus"],
            [],
        )
        self.assertEqual(report["deck_inventory"]["invalid_rows"], [])


if __name__ == "__main__":
    unittest.main()
