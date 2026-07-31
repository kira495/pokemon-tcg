"""Generation-two adversarial paraphrase contracts."""

from __future__ import annotations

import json
import re
import unittest

from pokemon_tcg_ai.effects.ir import canonical_body_json, to_data

from tests.effects.cases.adversarial import (
    audit_adversarial_case,
    compile_adversarial_case,
)
from tests.effects.cases.adversarial_v2 import (
    ADVERSARIAL_V2_CASES,
    adversarial_v2_coverage,
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


class AdversarialV2SemanticContractTest(unittest.TestCase):
    def test_v2_inventory_is_balanced_and_nontrivial(self) -> None:
        coverage = adversarial_v2_coverage()

        self.assertEqual(coverage["cases"], 40)
        self.assertEqual(
            coverage["risk_classes"],
            {
                "cross_player_independence": 8,
                "negation_and_exceptions": 8,
                "quantifiers_and_distribution": 8,
                "replacement_and_failure": 8,
                "trigger_payload_and_history": 8,
            },
        )
        self.assertTrue(
            {
                "attack",
                "ability",
                "Item",
                "Supporter",
                "Stadium",
                "Pokémon Tool",
                "Special Energy",
            }.issubset(coverage["source_kinds"])
        )


def _make_semantic_test(index, case):
    def test(self: AdversarialV2SemanticContractTest) -> None:
        result = compile_adversarial_case(case, 1_000 + index)
        errors = audit_adversarial_case(result, case)
        self.assertEqual(
            errors,
            (),
            f"{case.risk_class}/{case.name}\nsource={case.text}\n"
            + "\n".join(errors),
        )

    return test


class AdversarialV2MetadataInvarianceTest(unittest.TestCase):
    pass


def _make_metadata_test(index, case):
    def test(self: AdversarialV2MetadataInvarianceTest) -> None:
        result = compile_adversarial_case(case, 1_000 + index)
        alternate = compile_adversarial_case(
            case,
            1_000 + index,
            alternate_metadata=True,
        )

        self.assertEqual(alternate.status, result.status)
        self.assertEqual(
            canonical_body_json(alternate.effect),
            canonical_body_json(result.effect),
            "changing only card metadata changed body semantics",
        )
        self.assertEqual(
            json.dumps(to_data(alternate.effect.activation), sort_keys=True),
            json.dumps(to_data(result.effect.activation), sort_keys=True),
            "changing only card metadata changed activation semantics",
        )

    return test


for _index, _case in enumerate(ADVERSARIAL_V2_CASES):
    setattr(
        AdversarialV2SemanticContractTest,
        f"test_v2_contract_{_index + 1:02d}_{_slug(_case.name)}",
        _make_semantic_test(_index, _case),
    )
    setattr(
        AdversarialV2MetadataInvarianceTest,
        f"test_v2_metadata_{_index + 1:02d}_{_slug(_case.name)}",
        _make_metadata_test(_index, _case),
    )


if __name__ == "__main__":
    unittest.main()
