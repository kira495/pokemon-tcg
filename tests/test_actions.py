from __future__ import annotations

import json
import unittest
from pathlib import Path

import pokemon_tcg_ai.actions as actions_module
from pokemon_tcg_ai.actions import (
    AbilityOption,
    AttachOption,
    AttackOption,
    CardOption,
    DiscardOption,
    EndOption,
    EnergyCardOption,
    EnergyOption,
    EvolveOption,
    NoOption,
    NumberOption,
    PlayOption,
    PromptState,
    RetreatOption,
    SelectionPrompt,
    SkillOption,
    SpecialConditionOption,
    ToolCardOption,
    UnknownOption,
    YesOption,
    parse_action_option,
    parse_action_options,
    parse_selection_prompt,
)
from pokemon_tcg_ai.cabt_protocol import (
    AreaType,
    CABT_ADVISORY_FINGERPRINT,
    CABT_PROTOCOL_FINGERPRINT,
    OptionType,
    SelectContext,
    SelectType,
    SpecialConditionType,
)


ROOT = Path(__file__).resolve().parents[1]
LINUX_FIXTURE = (
    ROOT / "tests" / "fixtures" / "cabt_protocol" / "linux_v1_prompts.json"
)


def _prompt(
    *,
    select_type: int,
    context: int,
    options: list[object],
    min_count: int = 1,
    max_count: int = 1,
) -> dict:
    return {
        "select": {
            "type": select_type,
            "context": context,
            "minCount": min_count,
            "maxCount": max_count,
            "remainDamageCounter": 0,
            "remainEnergyCost": 0,
            "contextCard": None,
            "effect": None,
            "deck": None,
            "option": options,
        }
    }


class SelectionPromptFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(LINUX_FIXTURE.read_text(encoding="utf-8"))

    def test_fixture_is_pinned_to_current_protocol_contract(self) -> None:
        self.assertEqual(
            self.fixture["protocol_fingerprint"],
            CABT_PROTOCOL_FINGERPRINT,
        )
        self.assertEqual(
            self.fixture["protocol_advisory_fingerprint"],
            CABT_ADVISORY_FINGERPRINT,
        )
        self.assertEqual(self.fixture["platform"], "linux/amd64")

    def test_historical_linux_prompts_parse_losslessly(self) -> None:
        for case in self.fixture["cases"]:
            with self.subTest(case=case["name"]):
                raw_select = case["select"]
                prompt = parse_selection_prompt({"select": raw_select})
                self.assertIsInstance(prompt, SelectionPrompt)
                assert prompt is not None
                self.assertEqual(prompt.raw, raw_select)
                self.assertEqual(prompt.issues, ())
                self.assertEqual(
                    prompt.select_type.name,
                    case["expected_select_type"],
                )
                self.assertEqual(
                    prompt.context.name,
                    case["expected_context"],
                )
                self.assertEqual(
                    [type(option).__name__ for option in prompt.options],
                    case["expected_option_classes"],
                )
                self.assertEqual(
                    [option.option_type.name for option in prompt.options],
                    case["expected_option_types"],
                )
                expected_areas = case.get("expected_areas")
                if expected_areas is not None:
                    self.assertEqual(
                        [option.area.name for option in prompt.options],
                        expected_areas,
                    )
                self.assertEqual(
                    [option.raw for option in prompt.options],
                    raw_select["option"],
                )

    def test_same_to_hand_context_preserves_distinct_source_areas(self) -> None:
        cases = {case["name"]: case for case in self.fixture["cases"]}
        deck_prompt = parse_selection_prompt(
            {"select": cases["deck_search_to_hand"]["select"]}
        )
        prize_prompt = parse_selection_prompt(
            {"select": cases["prize_to_hand"]["select"]}
        )
        assert deck_prompt is not None
        assert prize_prompt is not None

        self.assertEqual(deck_prompt.context, SelectContext.TO_HAND)
        self.assertEqual(prize_prompt.context, SelectContext.TO_HAND)
        self.assertEqual(deck_prompt.options[0].area, AreaType.DECK)
        self.assertEqual(prize_prompt.options[0].area, AreaType.PRIZE)
        self.assertFalse(hasattr(deck_prompt.options[0], "kind"))

    def test_malformed_prompt_is_preserved_but_never_actionable(self) -> None:
        prompt = parse_selection_prompt({"select": ["not", "an", "object"]})
        assert prompt is not None

        self.assertEqual(prompt.state, PromptState.INVALID)
        self.assertFalse(prompt.is_actionable)
        self.assertEqual(
            {issue.code for issue in prompt.validate_selection([])},
            {"selection_on_invalid_prompt"},
        )

        nested = _prompt(
            select_type=int(SelectType.YES_NO),
            context=int(SelectContext.IS_FIRST),
            options=[{"type": int(OptionType.YES)}],
        )
        nested["select"]["contextCard"] = ["not", "an", "object"]
        prompt = parse_selection_prompt(nested)
        assert prompt is not None
        self.assertEqual(prompt.state, PromptState.INVALID)
        self.assertIn(
            "invalid_object_field",
            {issue.code for issue in prompt.issues},
        )

    def test_retained_prompt_payload_is_deeply_immutable(self) -> None:
        raw = _prompt(
            select_type=int(SelectType.YES_NO),
            context=int(SelectContext.ACTIVATE),
            options=[{"type": int(OptionType.YES)}],
        )
        raw["select"]["contextCard"] = {"id": 1, "nested": [1, 2]}
        prompt = parse_selection_prompt(raw)
        assert prompt is not None
        assert prompt.context_card is not None

        raw["select"]["contextCard"]["id"] = 999
        raw["select"]["contextCard"]["nested"].append(3)
        self.assertEqual(prompt.context_card["id"], 1)
        self.assertEqual(prompt.context_card["nested"], [1, 2])
        with self.assertRaises(TypeError):
            prompt.context_card["id"] = 2


class TypedActionOptionTest(unittest.TestCase):
    def test_all_seventeen_option_payloads_have_exact_types(self) -> None:
        cases = [
            ({"type": 0, "number": 3}, NumberOption),
            ({"type": 1}, YesOption),
            ({"type": 2}, NoOption),
            (
                {"type": 3, "area": 1, "index": 2, "playerIndex": 0},
                CardOption,
            ),
            (
                {
                    "type": 4,
                    "area": 4,
                    "index": 0,
                    "playerIndex": 0,
                    "toolIndex": 1,
                },
                ToolCardOption,
            ),
            (
                {
                    "type": 5,
                    "area": 5,
                    "index": 2,
                    "playerIndex": 1,
                    "energyIndex": 3,
                },
                EnergyCardOption,
            ),
            (
                {
                    "type": 6,
                    "area": 4,
                    "index": 0,
                    "playerIndex": 0,
                    "energyIndex": 1,
                    "count": 2,
                },
                EnergyOption,
            ),
            ({"type": 7, "index": 4}, PlayOption),
            (
                {
                    "type": 8,
                    "area": 2,
                    "index": 3,
                    "inPlayArea": 5,
                    "inPlayIndex": 1,
                },
                AttachOption,
            ),
            (
                {
                    "type": 9,
                    "area": 2,
                    "index": 3,
                    "inPlayArea": 4,
                    "inPlayIndex": 0,
                },
                EvolveOption,
            ),
            ({"type": 10, "area": 5, "index": 2}, AbilityOption),
            ({"type": 11, "area": 4, "index": 0}, DiscardOption),
            ({"type": 12}, RetreatOption),
            ({"type": 13, "attackId": 123}, AttackOption),
            ({"type": 14}, EndOption),
            ({"type": 15, "cardId": 1234, "serial": 55}, SkillOption),
            (
                {"type": 16, "specialConditionType": 4},
                SpecialConditionOption,
            ),
        ]

        for choice_index, (raw, expected_class) in enumerate(cases):
            with self.subTest(option_type=raw["type"]):
                option = parse_action_option(raw, choice_index)
                self.assertIs(type(option), expected_class)
                self.assertEqual(option.choice_index, choice_index)
                self.assertEqual(option.index, choice_index)
                self.assertEqual(option.option_type, OptionType(raw["type"]))
                self.assertEqual(option.raw_type, raw["type"])
                self.assertEqual(option.raw, raw)
                self.assertEqual(option.issues, ())

    def test_payload_fields_are_typed_without_losing_raw_names(self) -> None:
        attach = parse_action_option(
            {
                "type": 8,
                "area": 2,
                "index": 3,
                "inPlayArea": 5,
                "inPlayIndex": 1,
            },
            0,
        )
        self.assertIsInstance(attach, AttachOption)
        assert isinstance(attach, AttachOption)
        self.assertEqual(attach.card_area, AreaType.HAND)
        self.assertEqual(attach.card_index, 3)
        self.assertEqual(attach.in_play_area, AreaType.BENCH)
        self.assertEqual(attach.in_play_index, 1)
        self.assertEqual(attach.raw["inPlayArea"], 5)

        special = parse_action_option(
            {"type": 16, "specialConditionType": 4},
            1,
        )
        self.assertIsInstance(special, SpecialConditionOption)
        assert isinstance(special, SpecialConditionOption)
        self.assertEqual(
            special.special_condition_type,
            SpecialConditionType.CONFUSE,
        )

    def test_cards_attached_cards_and_energy_units_are_distinct_types(self) -> None:
        card = parse_action_option(
            {"type": 3, "area": 1, "index": 0, "playerIndex": 0},
            0,
        )
        energy_card = parse_action_option(
            {
                "type": 5,
                "area": 4,
                "index": 0,
                "playerIndex": 0,
                "energyIndex": 0,
            },
            1,
        )
        energy_unit = parse_action_option(
            {
                "type": 6,
                "area": 4,
                "index": 0,
                "playerIndex": 0,
                "energyIndex": 0,
                "count": 2,
            },
            2,
        )

        self.assertIs(type(card), CardOption)
        self.assertIs(type(energy_card), EnergyCardOption)
        self.assertIs(type(energy_unit), EnergyOption)
        self.assertNotIsInstance(energy_card, CardOption)
        self.assertNotIsInstance(energy_unit, EnergyCardOption)

    def test_option_positions_survive_malformed_entries(self) -> None:
        obs = _prompt(
            select_type=0,
            context=0,
            options=[
                {"type": 7, "index": 2},
                "malformed",
                {"type": 14},
            ],
        )
        prompt = parse_selection_prompt(obs)
        assert prompt is not None

        self.assertEqual([option.choice_index for option in prompt.options], [0, 1, 2])
        self.assertIsInstance(prompt.options[1], UnknownOption)
        self.assertEqual(prompt.options[1].raw, "malformed")
        self.assertIn("invalid_option_shape", {issue.code for issue in prompt.issues})

    def test_missing_fields_are_reported_without_fabricated_defaults(self) -> None:
        option = parse_action_option(
            {"type": 6, "area": 4, "index": 0},
            0,
        )
        self.assertIsInstance(option, EnergyOption)
        assert isinstance(option, EnergyOption)
        self.assertIsNone(option.player_index)
        self.assertIsNone(option.energy_index)
        self.assertIsNone(option.count)
        self.assertEqual(
            [issue.code for issue in option.issues],
            [
                "missing_required_field",
                "missing_required_field",
                "missing_required_field",
            ],
        )


class ForwardCompatibilityTest(unittest.TestCase):
    def test_unknown_enum_values_remain_raw_and_inspectable(self) -> None:
        raw_select = {
            "type": 88,
            "context": 99,
            "minCount": 0,
            "maxCount": 1,
            "remainDamageCounter": 0,
            "remainEnergyCost": 0,
            "contextCard": None,
            "effect": None,
            "deck": None,
            "option": [{"type": 77, "futureField": "preserved"}],
        }
        prompt = parse_selection_prompt({"select": raw_select})
        assert prompt is not None

        self.assertEqual(prompt.select_type, 88)
        self.assertEqual(prompt.context, 99)
        self.assertEqual(prompt.raw_type, 88)
        self.assertEqual(prompt.raw_context, 99)
        self.assertIsInstance(prompt.options[0], UnknownOption)
        self.assertEqual(prompt.options[0].option_type, 77)
        self.assertEqual(
            prompt.options[0].raw,
            {"type": 77, "futureField": "preserved"},
        )
        self.assertEqual(
            {issue.code for issue in prompt.issues},
            {
                "unknown_select_type",
                "unknown_select_context",
                "unknown_option_type",
            },
        )

    def test_unknown_area_and_special_condition_stay_numeric(self) -> None:
        card = parse_action_option(
            {"type": 3, "area": 99, "index": 0, "playerIndex": 0},
            0,
        )
        special = parse_action_option(
            {"type": 16, "specialConditionType": 99},
            1,
        )

        self.assertIsInstance(card, CardOption)
        self.assertEqual(card.area, 99)
        self.assertEqual({issue.code for issue in card.issues}, {"unknown_area_type"})
        self.assertIsInstance(special, SpecialConditionOption)
        self.assertEqual(special.special_condition_type, 99)
        self.assertEqual(
            {issue.code for issue in special.issues},
            {"unknown_special_condition_type"},
        )

    def test_engine_internal_areas_are_typed_with_advisory_issues(self) -> None:
        card = parse_action_option(
            {"type": 3, "area": 15, "index": 0, "playerIndex": 0},
            0,
        )
        all_area = parse_action_option(
            {"type": 3, "area": 0, "index": 0, "playerIndex": 0},
            1,
        )
        attach = parse_action_option(
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 15,
                "inPlayIndex": 0,
            },
            2,
        )
        self.assertEqual(card.area, AreaType.ME)
        self.assertEqual(all_area.area, AreaType.ALL)
        self.assertEqual(attach.in_play_area, AreaType.ME)
        for option in (card, all_area, attach):
            with self.subTest(option=option):
                self.assertEqual(
                    {issue.code for issue in option.issues},
                    {"internal_or_unobserved_area_on_wire"},
                )

    def test_non_integer_wire_values_are_not_silently_coerced(self) -> None:
        prompt = parse_selection_prompt(
            _prompt(
                select_type=1,
                context=7,
                options=[{"type": "3", "area": 1, "index": 0, "playerIndex": 0}],
            )
        )
        assert prompt is not None

        self.assertIsInstance(prompt.options[0], UnknownOption)
        self.assertIsNone(prompt.options[0].option_type)
        self.assertIn(
            "invalid_integer_field",
            {issue.code for issue in prompt.issues},
        )


class PromptValidationTest(unittest.TestCase):
    def test_prompt_detects_option_and_context_type_mismatches(self) -> None:
        prompt = parse_selection_prompt(
            _prompt(
                select_type=SelectType.YES_NO,
                context=SelectContext.TO_HAND,
                options=[{"type": OptionType.CARD, "area": 1, "index": 0, "playerIndex": 0}],
            )
        )
        assert prompt is not None

        self.assertEqual(
            {issue.code for issue in prompt.issues},
            {
                "option_type_mismatch",
                "context_select_type_mismatch",
            },
        )

    def test_agent_selection_indexes_are_checked_like_cabt(self) -> None:
        prompt = parse_selection_prompt(
            _prompt(
                select_type=SelectType.YES_NO,
                context=SelectContext.IS_FIRST,
                options=[{"type": 1}, {"type": 2}],
            )
        )
        assert prompt is not None

        self.assertEqual(prompt.validate_selection([0]), ())
        self.assertEqual(
            {issue.code for issue in prompt.validate_selection([])},
            {"selection_below_min_count"},
        )
        self.assertEqual(
            {issue.code for issue in prompt.validate_selection([0, 0, 5])},
            {
                "selection_above_max_count",
                "duplicate_selection_index",
                "selection_index_out_of_range",
            },
        )
        self.assertEqual(
            {issue.code for issue in prompt.validate_selection([True])},
            {"invalid_selection_index"},
        )

    def test_null_select_and_compatibility_option_helper(self) -> None:
        self.assertIsNone(parse_selection_prompt({"select": None}))
        self.assertEqual(parse_action_options({"select": None}), ())

        obs = _prompt(
            select_type=SelectType.YES_NO,
            context=SelectContext.IS_FIRST,
            options=[{"type": 1}, {"type": 2}],
        )
        self.assertEqual(
            tuple(type(option) for option in parse_action_options(obs)),
            (YesOption, NoOption),
        )

    def test_triple_only_action_kind_classifier_is_removed(self) -> None:
        self.assertFalse(hasattr(actions_module, "ActionKind"))
        self.assertFalse(hasattr(actions_module, "KNOWN_ACTION_CODES"))


if __name__ == "__main__":
    unittest.main()
