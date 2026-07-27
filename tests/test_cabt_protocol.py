from __future__ import annotations

import unittest

from pokemon_tcg_ai.cabt_protocol import (
    AreaType,
    CABT_PROTOCOL_FINGERPRINT,
    CABT_PROTOCOL_NAME,
    CABT_PROTOCOL_SCHEMA_VERSION,
    CONTEXT_SELECT_TYPES,
    FinishReason,
    GameResult,
    LogType,
    OPTION_REQUIRED_FIELDS,
    OptionType,
    SELECT_OPTION_TYPES,
    SelectContext,
    SelectType,
    SpecialConditionType,
    WIRE_ENUM_OFFSETS,
    cabt_protocol_fingerprint,
    cabt_protocol_manifest,
    decode_wire_enum,
    wire_value,
)


class CabtProtocolEnumTest(unittest.TestCase):
    def test_select_type_matches_public_cabt_api(self) -> None:
        self.assertEqual(
            {member.name: member.value for member in SelectType},
            {
                "MAIN": 0,
                "CARD": 1,
                "ATTACHED_CARD": 2,
                "CARD_OR_ATTACHED_CARD": 3,
                "ENERGY": 4,
                "SKILL": 5,
                "ATTACK": 6,
                "EVOLVE": 7,
                "COUNT": 8,
                "YES_NO": 9,
                "SPECIAL_CONDITION": 10,
            },
        )

    def test_select_context_matches_public_cabt_api(self) -> None:
        expected_names = (
            "MAIN",
            "SETUP_ACTIVE_POKEMON",
            "SETUP_BENCH_POKEMON",
            "SWITCH",
            "TO_ACTIVE",
            "TO_BENCH",
            "TO_FIELD",
            "TO_HAND",
            "DISCARD",
            "TO_DECK",
            "TO_DECK_BOTTOM",
            "TO_PRIZE",
            "NOT_MOVE",
            "DAMAGE_COUNTER",
            "DAMAGE_COUNTER_ANY",
            "DAMAGE",
            "REMOVE_DAMAGE_COUNTER",
            "HEAL",
            "EVOLVES_FROM",
            "EVOLVES_TO",
            "DEVOLVE",
            "ATTACH_FROM",
            "ATTACH_TO",
            "DETACH_FROM",
            "LOOK",
            "EFFECT_TARGET",
            "DISCARD_ENERGY_CARD",
            "DISCARD_TOOL_CARD",
            "SWITCH_ENERGY_CARD",
            "DISCARD_CARD_OR_ATTACHED_CARD",
            "DISCARD_ENERGY",
            "TO_HAND_ENERGY",
            "TO_DECK_ENERGY",
            "SWITCH_ENERGY",
            "SKILL_ORDER",
            "ATTACK",
            "DISABLE_ATTACK",
            "EVOLVE",
            "DRAW_COUNT",
            "DAMAGE_COUNTER_COUNT",
            "REMOVE_DAMAGE_COUNTER_COUNT",
            "IS_FIRST",
            "MULLIGAN",
            "ACTIVATE",
            "FIRST_EFFECT",
            "MORE_DEVOLVE",
            "COIN_HEAD",
            "AFFECT_SPECIAL_CONDITION",
            "RECOVER_SPECIAL_CONDITION",
        )
        self.assertEqual(
            tuple(member.name for member in SelectContext),
            expected_names,
        )
        self.assertEqual(
            tuple(member.value for member in SelectContext),
            tuple(range(49)),
        )

    def test_option_type_matches_public_cabt_api(self) -> None:
        self.assertEqual(
            tuple(member.name for member in OptionType),
            (
                "NUMBER",
                "YES",
                "NO",
                "CARD",
                "TOOL_CARD",
                "ENERGY_CARD",
                "ENERGY",
                "PLAY",
                "ATTACH",
                "EVOLVE",
                "ABILITY",
                "DISCARD",
                "RETREAT",
                "ATTACK",
                "END",
                "SKILL",
                "SPECIAL_CONDITION",
            ),
        )
        self.assertEqual(
            tuple(member.value for member in OptionType),
            tuple(range(17)),
        )

    def test_area_and_special_condition_match_public_cabt_api(self) -> None:
        self.assertEqual(
            {member.name: member.value for member in AreaType},
            {
                "DECK": 1,
                "HAND": 2,
                "DISCARD": 3,
                "ACTIVE": 4,
                "BENCH": 5,
                "PRIZE": 6,
                "STADIUM": 7,
                "ENERGY": 8,
                "TOOL": 9,
                "PRE_EVOLUTION": 10,
                "PLAYER": 11,
                "LOOKING": 12,
            },
        )
        self.assertEqual(
            {member.name: member.value for member in SpecialConditionType},
            {
                "POISON": 0,
                "BURN": 1,
                "SLEEP": 2,
                "PARALYZE": 3,
                "CONFUSE": 4,
            },
        )

    def test_cabt_serialization_offsets_are_explicit(self) -> None:
        self.assertEqual(
            dict(WIRE_ENUM_OFFSETS),
            {
                "SelectType": -1,
                "SelectContext": -1,
                "OptionType": 0,
                "AreaType": 0,
                "SpecialConditionType": 0,
                "LogType": 0,
                "GameResult": -1,
                "FinishReason": 0,
            },
        )

    def test_log_result_and_finish_reason_match_public_cabt_api(self) -> None:
        self.assertEqual(
            tuple(member.value for member in LogType),
            tuple(range(24)),
        )
        self.assertEqual(
            {member.name: member.value for member in GameResult},
            {
                "IN_PROGRESS": -1,
                "PLAYER_0_WIN": 0,
                "PLAYER_1_WIN": 1,
                "DRAW": 2,
            },
        )
        self.assertEqual(
            {member.name: member.value for member in FinishReason},
            {
                "NONE": 0,
                "PRIZES_TAKEN": 1,
                "EMPTY_DECK": 2,
                "NO_ACTIVE_POKEMON": 3,
                "CARD_EFFECT": 4,
                "OTHER": 9,
            },
        )


class CabtProtocolContractTest(unittest.TestCase):
    def test_every_context_has_one_expected_select_type(self) -> None:
        self.assertEqual(set(CONTEXT_SELECT_TYPES), set(SelectContext))
        self.assertEqual(
            CONTEXT_SELECT_TYPES[SelectContext.TO_HAND],
            SelectType.CARD,
        )
        self.assertEqual(
            CONTEXT_SELECT_TYPES[SelectContext.DISCARD_ENERGY_CARD],
            SelectType.ATTACHED_CARD,
        )
        self.assertEqual(
            CONTEXT_SELECT_TYPES[SelectContext.DISCARD_ENERGY],
            SelectType.ENERGY,
        )

    def test_every_select_and_option_type_has_a_shape_contract(self) -> None:
        self.assertEqual(set(SELECT_OPTION_TYPES), set(SelectType))
        self.assertEqual(set(OPTION_REQUIRED_FIELDS), set(OptionType))
        all_allowed = set().union(*SELECT_OPTION_TYPES.values())
        self.assertEqual(all_allowed, set(OptionType))
        self.assertEqual(
            SELECT_OPTION_TYPES[SelectType.MAIN],
            {
                OptionType.PLAY,
                OptionType.ATTACH,
                OptionType.EVOLVE,
                OptionType.ABILITY,
                OptionType.DISCARD,
                OptionType.RETREAT,
                OptionType.ATTACK,
                OptionType.END,
            },
        )
        self.assertEqual(
            OPTION_REQUIRED_FIELDS[OptionType.ENERGY],
            ("area", "index", "playerIndex", "energyIndex", "count"),
        )

    def test_unknown_values_round_trip_as_integers(self) -> None:
        self.assertEqual(decode_wire_enum(OptionType, 99), 99)
        self.assertEqual(wire_value(decode_wire_enum(OptionType, 99)), 99)
        self.assertIsNone(decode_wire_enum(OptionType, None))
        self.assertIsNone(wire_value(None))
        self.assertEqual(
            decode_wire_enum(OptionType, 9),
            OptionType.EVOLVE,
        )

    def test_protocol_manifest_and_fingerprint_are_stable(self) -> None:
        manifest = cabt_protocol_manifest()
        self.assertEqual(manifest["name"], CABT_PROTOCOL_NAME)
        self.assertEqual(
            manifest["schema_version"],
            CABT_PROTOCOL_SCHEMA_VERSION,
        )
        self.assertEqual(
            CABT_PROTOCOL_FINGERPRINT,
            "13109f4536692c0fabbbdb814a41f443f2fdb3d7bdf90e52fd3440616b10c732",
        )
        self.assertEqual(
            cabt_protocol_fingerprint(),
            CABT_PROTOCOL_FINGERPRINT,
        )


if __name__ == "__main__":
    unittest.main()
