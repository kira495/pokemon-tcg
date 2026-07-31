from __future__ import annotations

import unittest

from pokemon_tcg_ai.actions import parse_selection_prompt
from pokemon_tcg_ai.policies.base import Decision, RankedOption, legal_fallback


def _prompt(minimum: int, maximum: int, option_count: int):
    return parse_selection_prompt(
        {
            "select": {
                "type": 9,
                "context": 43,
                "minCount": minimum,
                "maxCount": maximum,
                "remainDamageCounter": 0,
                "remainEnergyCost": 0,
                "contextCard": None,
                "effect": None,
                "deck": None,
                "option": [
                    {"type": 1 if index == 0 else 2}
                    for index in range(option_count)
                ],
            }
        }
    )


class PolicyContractTest(unittest.TestCase):
    def test_fallback_obeys_prompt_counts(self) -> None:
        prompt = _prompt(1, 1, 2)
        assert prompt is not None
        selected = legal_fallback(prompt)
        self.assertEqual(selected, (0,))
        self.assertEqual(prompt.validate_selection(selected), ())

    def test_zero_maximum_returns_empty_selection(self) -> None:
        prompt = _prompt(0, 0, 0)
        assert prompt is not None
        self.assertEqual(legal_fallback(prompt), ())

    def test_decision_preserves_explanation(self) -> None:
        decision = Decision(
            selected_indices=(1,),
            ranked_options=(
                RankedOption(
                    choice_index=1,
                    score=9.0,
                    reason="test",
                ),
            ),
            diagnostics={"effect_ids": ["card:1:attack:0"]},
        )
        self.assertEqual(decision.ranked_options[0].reason, "test")
        self.assertEqual(
            decision.diagnostics["effect_ids"][0],
            "card:1:attack:0",
        )


if __name__ == "__main__":
    unittest.main()
