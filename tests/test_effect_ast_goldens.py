from __future__ import annotations

import re
import unittest
from pathlib import Path

from pokemon_tcg_ai.effect_audit import load_raw_effect_records
from pokemon_tcg_ai.effect_schema import compile_effect

from tests.effect_ast_audit import ERROR
from tests.effect_ast_deep_audit import (
    CANONICAL_PHENOMENA,
    GOLDEN_CONTRACTS,
    audit_golden_contract,
    contract_coverage,
    find_contract_result,
)


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"
RECORDS, _ = load_raw_effect_records(CARD_DATA)


class ReviewedEffectContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        results = []
        parser_errors = {}
        for record in RECORDS:
            try:
                results.append(compile_effect(record))
            except Exception as exc:
                parser_errors[
                    (record.card_id, record.source_kind, record.component_name)
                ] = exc
        cls.results = tuple(results)
        cls.parser_errors = parser_errors

    def test_contract_set_covers_all_semantic_dimensions(self) -> None:
        coverage = contract_coverage()

        self.assertGreaterEqual(coverage["contracts"], 140)
        self.assertLessEqual(coverage["contracts"], 200)
        self.assertGreaterEqual(coverage["cards"], 120)
        self.assertGreaterEqual(len(coverage["operations"]), 20)
        self.assertGreaterEqual(len(coverage["nodes"]), 10)
        self.assertEqual(len(coverage["dimensions"]), 10)
        self.assertTrue(
            {
                "attack",
                "ability",
                "Special Energy",
                "Item",
                "Pokémon Tool",
                "Supporter",
                "Stadium",
                "tera_rule",
            }.issubset(coverage["source_kinds"])
        )
        self.assertTrue(
            set(CANONICAL_PHENOMENA).issubset(coverage["phenomena"])
        )
        for phenomenon in CANONICAL_PHENOMENA:
            self.assertGreaterEqual(
                coverage["phenomena"][phenomenon],
                7,
                phenomenon,
            )

    def test_contract_keys_are_unique_and_classified(self) -> None:
        keys = [contract.key for contract in GOLDEN_CONTRACTS]
        self.assertEqual(len(keys), len(set(keys)))
        for contract in GOLDEN_CONTRACTS:
            self.assertTrue(contract.phenomena, contract.key)
            self.assertTrue(
                set(contract.phenomena).issubset(
                    {*CANONICAL_PHENOMENA, "cross_feature_regression"}
                ),
                contract.key,
            )


def _contract_test_name(index, contract) -> str:
    component = re.sub(
        r"[^a-z0-9]+", "_", contract.component_name.lower()
    ).strip("_")
    return f"test_golden_{index:02d}_card_{contract.card_id:04d}_{component}"


def _make_contract_test(contract):
    def test(self: ReviewedEffectContractTest) -> None:
        parser_error = self.parser_errors.get(contract.key)
        if parser_error is not None:
            self.fail(
                f"parser raised {type(parser_error).__name__}: {parser_error}\n"
                f"contract={contract.description}"
            )
        result = find_contract_result(self.results, contract)
        errors = tuple(
            finding
            for finding in audit_golden_contract(result, contract)
            if finding.severity == ERROR
        )
        self.assertEqual(
            errors,
            (),
            "\n".join(
                f"{item.code}: {item.effect_id}: {item.message}"
                for item in errors
            ),
        )

    test.__doc__ = contract.description
    return test


for _index, _contract in enumerate(GOLDEN_CONTRACTS, start=1):
    _name = _contract_test_name(_index, _contract)
    setattr(ReviewedEffectContractTest, _name, _make_contract_test(_contract))


if __name__ == "__main__":
    unittest.main()
