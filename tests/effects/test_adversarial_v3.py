"""Generation-three relational adversarial contracts."""

from __future__ import annotations

import json
import re
import unittest

from pokemon_tcg_ai.effects.ir import canonical_body_json, to_data
from tests.effects.cases.adversarial import (
    compile_adversarial_case,
)
from tests.effects.cases.adversarial_v3 import (
    ADVERSARIAL_V3_CASES,
    adversarial_v3_coverage,
    audit_adversarial_v3_case,
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def audit_v3_case(index, case):
    result = compile_adversarial_case(case, 2_000 + index)
    return result, audit_adversarial_v3_case(result, case)


class AdversarialV3SemanticContractTest(unittest.TestCase):
    def test_v3_inventory_is_relational_and_balanced(self) -> None:
        coverage = adversarial_v3_coverage()

        self.assertEqual(coverage["cases"], 40)
        self.assertEqual(
            coverage["risk_classes"],
            {
                "binding_identity_and_sets": 8,
                "event_payload_and_actor": 8,
                "nested_branch_random_and_failure": 8,
                "quantity_distribution_and_order": 8,
                "timing_replacement_and_lifetime": 8,
            },
        )
        self.assertGreaterEqual(coverage["binding_flow_contracts"], 30)
        self.assertEqual(coverage["distinct_role_contracts"], 1)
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
    def test(self: AdversarialV3SemanticContractTest) -> None:
        _, errors = audit_v3_case(index, case)
        self.assertEqual(
            errors,
            (),
            f"{case.risk_class}/{case.name}\nsource={case.text}\n"
            + "\n".join(errors),
        )

    return test


class AdversarialV3MetadataInvarianceTest(unittest.TestCase):
    pass


def _make_metadata_test(index, case):
    def test(self: AdversarialV3MetadataInvarianceTest) -> None:
        result = compile_adversarial_case(case, 2_000 + index)
        alternate = compile_adversarial_case(
            case,
            2_000 + index,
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


for _index, _case in enumerate(ADVERSARIAL_V3_CASES):
    setattr(
        AdversarialV3SemanticContractTest,
        f"test_v3_contract_{_index + 1:02d}_{_slug(_case.name)}",
        _make_semantic_test(_index, _case),
    )
    setattr(
        AdversarialV3MetadataInvarianceTest,
        f"test_v3_metadata_{_index + 1:02d}_{_slug(_case.name)}",
        _make_metadata_test(_index, _case),
    )


if __name__ == "__main__":
    unittest.main()
