"""High-priority adversarial tests for semantic AST correctness."""

from __future__ import annotations

import json
import re
import unittest

from pokemon_tcg_ai.effects.ir import canonical_body_json, to_data

from tests.effects.cases.adversarial import (
    ADVERSARIAL_CASES,
    ADVERSARIAL_PAIRS,
    adversarial_coverage,
    audit_adversarial_case,
    compile_adversarial_case,
)
from tests.effects.support.audit import ERROR, audit_metamorphic_probes


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


class AdversarialSemanticContractTest(unittest.TestCase):
    def test_adversarial_inventory_is_balanced(self) -> None:
        coverage = adversarial_coverage()

        self.assertEqual(coverage["cases"], 40)
        self.assertEqual(coverage["pairs"], 12)
        self.assertEqual(
            coverage["risk_classes"],
            {
                "binding_dataflow": 8,
                "branching_and_randomness": 8,
                "ordering_and_multiplicity": 8,
                "role_and_ownership": 8,
                "timing_and_lifetimes": 8,
            },
        )
        self.assertTrue(
            {"attack", "ability", "Item", "Supporter", "Pokémon Tool", "Special Energy"}
            .issubset(coverage["source_kinds"])
        )


def _make_case_test(index, case):
    def test(self: AdversarialSemanticContractTest) -> None:
        result = compile_adversarial_case(case, index)
        errors = audit_adversarial_case(result, case)
        self.assertEqual(
            errors,
            (),
            f"{case.risk_class}/{case.name}\nsource={case.text}\n"
            + "\n".join(errors),
        )

    return test


class AdversarialMetadataInvarianceTest(unittest.TestCase):
    pass


def _make_metadata_test(index, case):
    def test(self: AdversarialMetadataInvarianceTest) -> None:
        result = compile_adversarial_case(case, index)
        alternate = compile_adversarial_case(
            case,
            index,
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


for _index, _case_value in enumerate(ADVERSARIAL_CASES):
    setattr(
        AdversarialSemanticContractTest,
        f"test_contract_{_index + 1:02d}_{_slug(_case_value.name)}",
        _make_case_test(_index, _case_value),
    )
    setattr(
        AdversarialMetadataInvarianceTest,
        f"test_metadata_{_index + 1:02d}_{_slug(_case_value.name)}",
        _make_metadata_test(_index, _case_value),
    )


class AdversarialMinimalPairTest(unittest.TestCase):
    pass


def _make_pair_test(pair):
    def test(self: AdversarialMinimalPairTest) -> None:
        errors = tuple(
            finding
            for finding in audit_metamorphic_probes((pair,))
            if finding.severity == ERROR
        )
        self.assertEqual(
            errors,
            (),
            "\n".join(
                f"{finding.code}: {finding.message}"
                for finding in errors
            ),
        )

    return test


for _pair in ADVERSARIAL_PAIRS:
    setattr(
        AdversarialMinimalPairTest,
        f"test_{_slug(_pair.name)}",
        _make_pair_test(_pair),
    )


if __name__ == "__main__":
    unittest.main()
