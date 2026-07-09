from __future__ import annotations

import unittest

from pokemon_tcg_ai.actions import ActionKind, parse_action_options


class ActionParserTest(unittest.TestCase):
    def test_known_card_effect_contexts_are_named(self) -> None:
        cases = [
            ((1, 8, 3), ActionKind.CARD_DISCARD_COST),
            ((1, 21, 3), ActionKind.ATTACH_EFFECT_TARGET),
            ((1, 22, 3), ActionKind.ATTACH_EFFECT_SOURCE),
            ((1, 5, 3), ActionKind.PICK_TO_BENCH),
            ((1, 9, 3), ActionKind.RECOVER_FROM_DISCARD),
            ((1, 15, 3), ActionKind.ATTACK_EFFECT_TARGET),
            ((1, 10, 3), ActionKind.BOTTOM_DECK_COST),
            ((1, 11, 3), ActionKind.RESET_PRIZES),
            ((1, 13, 3), ActionKind.MOVE_DAMAGE_SOURCE),
            ((1, 16, 3), ActionKind.MOVE_DAMAGE_TARGET),
            ((1, 18, 3), ActionKind.EVOLUTION_EFFECT_SOURCE),
            ((1, 19, 3), ActionKind.EVOLUTION_EFFECT_CARD),
            ((1, 24, 3), ActionKind.INSPECT_PRIZE),
        ]

        for (select_type, context, raw_type), expected in cases:
            with self.subTest(key=(select_type, context, raw_type)):
                actions = parse_action_options(
                    {
                        "select": {
                            "type": select_type,
                            "context": context,
                            "option": [{"type": raw_type}],
                        }
                    }
                )

                self.assertEqual(actions[0].kind, expected)

    def test_known_non_card_effect_contexts_are_named(self) -> None:
        cases = [
            ((7, 37, 9), ActionKind.EFFECT_EVOLVE),
            ((8, 38, 0), ActionKind.NUMBER_CHOICE),
            ((0, 0, 11), ActionKind.PLAY_FOSSIL_AS_POKEMON),
            ((4, 31, 6), ActionKind.RETURN_ENERGY_TO_HAND),
            ((4, 33, 6), ActionKind.MOVE_ENERGY_EFFECT),
            ((6, 36, 13), ActionKind.CHOOSE_ATTACK_TO_DISABLE),
            ((9, 42, 1), ActionKind.YES),
            ((9, 42, 2), ActionKind.NO),
            ((9, 43, 1), ActionKind.YES),
            ((9, 43, 2), ActionKind.NO),
            ((9, 44, 1), ActionKind.YES),
            ((9, 44, 2), ActionKind.NO),
        ]

        for (select_type, context, raw_type), expected in cases:
            with self.subTest(key=(select_type, context, raw_type)):
                actions = parse_action_options(
                    {
                        "select": {
                            "type": select_type,
                            "context": context,
                            "option": [{"type": raw_type}],
                        }
                    }
                )

                self.assertEqual(actions[0].kind, expected)


if __name__ == "__main__":
    unittest.main()
