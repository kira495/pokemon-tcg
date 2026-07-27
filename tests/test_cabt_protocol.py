from __future__ import annotations

import re
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import pokemon_tcg_ai.cabt_protocol as cabt_protocol_module
from pokemon_tcg_ai.cabt_protocol import (
    AreaType,
    AREA_INTERNAL_OR_UNOBSERVED,
    AREA_PUBLIC_OR_UNCERTAIN,
    CABT_ADVISORY_FINGERPRINT,
    CABT_ADVISORY_SCHEMA_VERSION,
    CABT_PROTOCOL_FINGERPRINT,
    CABT_PROTOCOL_NAME,
    CABT_PROTOCOL_SCHEMA_VERSION,
    CONTEXT_SELECT_TYPES,
    FinishReason,
    GameResult,
    LogType,
    OPTION_EXPLICIT_PLAYER_INDEX_TYPES,
    OPTION_REQUIRED_FIELDS,
    OptionType,
    SELECT_OPTION_TYPES,
    SelectContext,
    SelectType,
    SpecialConditionType,
    WIRE_ENUM_OFFSETS,
    cabt_advisory_fingerprint,
    cabt_advisory_manifest,
    cabt_protocol_fingerprint,
    cabt_protocol_manifest,
    cabt_wire_fingerprint,
    cabt_wire_manifest,
    decode_wire_enum,
    wire_value,
)


ROOT = Path(__file__).resolve().parents[1]
API_TYPES_HEADER = ROOT / "simulator" / "ptcg_engine" / "ApiType.h"
TYPES_HEADER = ROOT / "simulator" / "ptcg_engine" / "Types.h"
TO_JSON_HEADER = ROOT / "simulator" / "ptcg_engine" / "ToJson.h"


def _cpp_enum(path: Path, enum_name: str) -> dict[str, int]:
    """Parse the simple vendored CABT enum-class declarations independently."""

    source = path.read_text(encoding="utf-8-sig")
    match = re.search(
        rf"enum\s+class\s+{re.escape(enum_name)}[^{{]*\{{(?P<body>.*?)\}}\s*;",
        source,
        flags=re.DOTALL,
    )
    if match is None:
        raise AssertionError(f"{enum_name} not found in {path}")
    members: dict[str, int] = {}
    next_value = 0
    for raw_member in match.group("body").split(","):
        member = re.sub(r"//.*", "", raw_member).strip()
        if not member:
            continue
        if "=" in member:
            name, expression = (part.strip() for part in member.split("=", 1))
            try:
                value = int(expression, 0)
            except ValueError as error:
                raise AssertionError(
                    f"unsupported {enum_name} expression {expression!r}"
                ) from error
        else:
            name = member
            value = next_value
        members[name] = value
        next_value = value + 1
    return members


def _pascal_case(name: str) -> str:
    return "".join(part.title() for part in name.split("_"))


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
                "ALL": 0,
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
                "PLAYING": 13,
                "DECK_BOTTOM": 14,
                "ME": 15,
                "EFFECTED": 16,
                "EFFECTED_PRE_TARGET": 17,
                "SELECTED_LIST": 18,
                "TRIGGER_SUBJECT": 19,
                "TRIGGER_OBJECT": 20,
                "ATTACH": 21,
                "TURN_PLAY": 22,
                "ATTACK_PRE_MY_TURN": 23,
                "TEMPORARY": 24,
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


class CabtProtocolHeaderOracleTest(unittest.TestCase):
    """Cross-check Python wire values against CABT rather than itself."""

    def _assert_matches_cpp(
        self,
        python_enum,
        *,
        header: Path,
        cpp_enum_name: str,
        offset: int = 0,
        skip_cpp: frozenset[str] = frozenset(),
        renames: dict[str, str] | None = None,
    ) -> None:
        cpp = _cpp_enum(header, cpp_enum_name)
        renames = renames or {}
        expected = {
            member.name: cpp[
                renames.get(member.name, _pascal_case(member.name))
            ]
            + offset
            for member in python_enum
        }
        represented_cpp_names = {
            renames.get(member.name, _pascal_case(member.name))
            for member in python_enum
        }
        self.assertEqual(
            represented_cpp_names,
            set(cpp).difference(skip_cpp),
        )
        self.assertEqual(
            {member.name: int(member) for member in python_enum},
            expected,
        )

    def test_every_observation_enum_matches_vendored_cabt_headers(self) -> None:
        self._assert_matches_cpp(
            SelectType,
            header=API_TYPES_HEADER,
            cpp_enum_name="SelectType",
            offset=-1,
            skip_cpp=frozenset({"None"}),
        )
        self._assert_matches_cpp(
            SelectContext,
            header=API_TYPES_HEADER,
            cpp_enum_name="SelectContext",
            offset=-1,
            skip_cpp=frozenset({"None"}),
        )
        self._assert_matches_cpp(
            OptionType,
            header=API_TYPES_HEADER,
            cpp_enum_name="SelectOptionType",
        )
        self._assert_matches_cpp(
            LogType,
            header=API_TYPES_HEADER,
            cpp_enum_name="LogType",
        )
        self._assert_matches_cpp(
            AreaType,
            header=TYPES_HEADER,
            cpp_enum_name="AreaType",
            renames={"DISCARD": "Trash"},
        )
        self._assert_matches_cpp(
            SpecialConditionType,
            header=TYPES_HEADER,
            cpp_enum_name="SelectSpecialConditionType",
        )

    def test_select_offsets_are_derived_from_cabt_serializer(self) -> None:
        source = TO_JSON_HEADER.read_text(encoding="utf-8-sig")
        self.assertIn(
            "std::max(0, (int)state.selectType - 1)",
            source,
        )
        self.assertIn(
            "std::max(0, (int)state.selectContext - 1)",
            source,
        )
        self.assertEqual(WIRE_ENUM_OFFSETS["SelectType"], -1)
        self.assertEqual(WIRE_ENUM_OFFSETS["SelectContext"], -1)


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
        self.assertEqual(
            OPTION_EXPLICIT_PLAYER_INDEX_TYPES,
            {
                OptionType.CARD,
                OptionType.TOOL_CARD,
                OptionType.ENERGY_CARD,
                OptionType.ENERGY,
            },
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
            "3fae3c40bbf6f8f39754f7d05d0d0ba6074adc579bb6404b42f18a11dde2f81c",
        )
        self.assertEqual(
            cabt_protocol_fingerprint(),
            CABT_PROTOCOL_FINGERPRINT,
        )
        self.assertEqual(cabt_wire_manifest(), manifest)
        self.assertEqual(
            cabt_wire_fingerprint(),
            CABT_PROTOCOL_FINGERPRINT,
        )

        advisory = cabt_advisory_manifest()
        self.assertEqual(
            advisory["schema_version"],
            CABT_ADVISORY_SCHEMA_VERSION,
        )
        self.assertEqual(
            cabt_advisory_fingerprint(),
            CABT_ADVISORY_FINGERPRINT,
        )
        self.assertEqual(
            CABT_ADVISORY_FINGERPRINT,
            "d667c440775331cfeb36f6141b8b52687b105324ea811edf83d541a51469a961",
        )
        self.assertNotIn("select_option_types", manifest)
        self.assertNotIn("context_select_types", manifest)
        self.assertIn("select_option_types", advisory)
        self.assertIn("context_select_types", advisory)

    def test_advisory_mutation_does_not_move_wire_fingerprint(self) -> None:
        original_wire = cabt_wire_fingerprint()
        original_advisory = cabt_advisory_fingerprint()
        mutated_contexts = dict(CONTEXT_SELECT_TYPES)
        mutated_contexts[SelectContext.MAIN] = SelectType.CARD

        with patch.object(
            cabt_protocol_module,
            "CONTEXT_SELECT_TYPES",
            MappingProxyType(mutated_contexts),
        ):
            self.assertEqual(cabt_wire_fingerprint(), original_wire)
            self.assertNotEqual(
                cabt_advisory_fingerprint(),
                original_advisory,
            )

    def test_area_reachability_is_advisory_and_exhaustive(self) -> None:
        self.assertFalse(
            AREA_PUBLIC_OR_UNCERTAIN.intersection(
                AREA_INTERNAL_OR_UNOBSERVED
            )
        )
        self.assertEqual(
            AREA_PUBLIC_OR_UNCERTAIN.union(
                AREA_INTERNAL_OR_UNOBSERVED
            ),
            frozenset(AreaType),
        )
        self.assertIn(AreaType.PLAYING, AREA_PUBLIC_OR_UNCERTAIN)
        self.assertIn(AreaType.TEMPORARY, AREA_INTERNAL_OR_UNOBSERVED)


if __name__ == "__main__":
    unittest.main()
