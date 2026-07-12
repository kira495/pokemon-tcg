"""Payability engine + Special Energy registry tests (Iteration 2 gates).

Covers each conditional Special Energy against real card definitions, the
unknown-card correction (unknown Special Energy must widen toward UNCERTAIN,
never toward "definitely unpayable"), and the corrected prize model.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.models import PokemonInPlay, Zone
from pokemon_tcg_ai.payability import (
    DEFINITELY_NOT_PAYABLE,
    DEFINITELY_PAYABLE,
    UNCERTAIN,
    SupplyUnit,
    attack_payability,
    attack_readiness,
    base_prize_worth,
    can_pay,
    damage_estimate,
    energy_supply,
    modeled_damage_vs,
)
from pokemon_tcg_ai.special_energy import (
    COVERAGE_UNKNOWN,
    SPECIAL_ENERGY_RULES,
    coverage_report,
    rule_for,
    unknown_max_provision,
)


ROOT = Path(__file__).resolve().parents[1]

NEO_UPPER = 10
LEGACY = 12
TEAM_ROCKETS = 15
PRISM = 16
IGNITION = 17
UNKNOWN_CARD_ID = 999_999


def _cards():
    if not hasattr(_cards, "value"):
        _cards.value = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    return _cards.value


def _find_card(predicate) -> int:
    for card in _cards().values():
        if predicate(card):
            return card.card_id
    raise AssertionError("no card in DB matches predicate")


def _pokemon(card_id: int, energies: tuple[int, ...]) -> PokemonInPlay:
    return PokemonInPlay(
        card_id=card_id,
        name="test",
        hp=100,
        max_hp=100,
        energies=energies,
        zone=Zone.ACTIVE,
    )


class CanPayTest(unittest.TestCase):
    def test_typed_needs_respect_types(self) -> None:
        fire = SupplyUnit(frozenset({"R"}))
        water = SupplyUnit(frozenset({"W"}))
        self.assertTrue(can_pay(("R", "C"), (fire, water)))
        self.assertFalse(can_pay(("R", "R"), (fire, water)))

    def test_wildcard_units_cover_anything(self) -> None:
        wild = SupplyUnit(None)
        self.assertTrue(can_pay(("P", "D"), (wild, wild)))

    def test_multi_type_unit(self) -> None:
        rocket = SupplyUnit(frozenset({"P", "D"}))
        self.assertTrue(can_pay(("P",), (rocket,)))
        self.assertFalse(can_pay(("R",), (rocket,)))

    def test_matching_is_exact_not_greedy(self) -> None:
        # A greedy assignment could burn the flexible unit on the colorless
        # need and fail; exact matching must succeed.
        fire_only = SupplyUnit(frozenset({"R"}))
        flexible = SupplyUnit(frozenset({"R", "W"}))
        self.assertTrue(can_pay(("W", "C"), (fire_only, flexible)))


class SpecialEnergyRegistryTest(unittest.TestCase):
    def test_every_db_special_energy_is_modeled_or_partial(self) -> None:
        report = coverage_report(_cards())
        self.assertEqual(report["counts"][COVERAGE_UNKNOWN], 0, report["cards"])
        self.assertGreaterEqual(report["counts"]["modeled"], 11)
        # Neo Upper is PARTIAL after the 2026-07 audit finding (engine exposed
        # a typed attack its 1x{C} base provision could not have paid).
        self.assertGreaterEqual(report["counts"]["partial"], 1)

    def test_unknown_bound_is_conservative(self) -> None:
        # Registry maxima include 3-unit providers (Ignition); the unknown
        # bound must never fall below the DB-wide maximum or the floor of 3.
        self.assertGreaterEqual(unknown_max_provision(), 3)

    def test_legacy_energy_provision_is_unconditional(self) -> None:
        rule = rule_for(LEGACY)
        self.assertEqual(rule.conditional_modes, ())
        self.assertIsNone(rule.base_mode.types)  # every type
        self.assertEqual(rule.base_mode.units, 1)
        self.assertIn("prize_modifier_minus_1_once_per_game", rule.unrelated_effects)


class ConditionalProvisionTest(unittest.TestCase):
    """Golden cases per conditional Special Energy, on real card definitions."""

    def test_neo_upper_on_stage2_provides_two_any(self) -> None:
        stage2 = _find_card(lambda card: card.is_stage2)
        mon = _pokemon(stage2, (NEO_UPPER,))
        supply = energy_supply(mon, _cards())
        self.assertEqual(len(supply.pessimistic), 2)
        self.assertTrue(all(unit.types is None for unit in supply.pessimistic))
        self.assertFalse(supply.has_unknown)

    def test_neo_upper_on_basic_is_uncertain_after_audit_finding(self) -> None:
        """The engine exposed a typed attack that a 1x{C}-only provision could
        not pay (audit 2026-07): off-Stage-2, Neo Upper's provision is
        undecidable — payability must stay UNCERTAIN, never definite."""
        basic = _find_card(lambda card: card.is_basic_pokemon)
        supply = energy_supply(_pokemon(basic, (NEO_UPPER,)), _cards())
        self.assertTrue(supply.has_unknown)
        self.assertEqual(len(supply.pessimistic), 0)
        self.assertEqual(len(supply.optimistic), unknown_max_provision())

    def test_prism_on_basic_is_rainbow(self) -> None:
        basic = _find_card(lambda card: card.is_basic_pokemon)
        supply = energy_supply(_pokemon(basic, (PRISM,)), _cards())
        self.assertIsNone(supply.pessimistic[0].types)

    def test_prism_on_evolution_is_colorless(self) -> None:
        stage1 = _find_card(lambda card: card.is_stage1)
        supply = energy_supply(_pokemon(stage1, (PRISM,)), _cards())
        self.assertEqual(supply.pessimistic[0].types, frozenset({"C"}))

    def test_ignition_on_evolution_provides_three(self) -> None:
        stage1 = _find_card(lambda card: card.is_stage1)
        supply = energy_supply(_pokemon(stage1, (IGNITION,)), _cards())
        self.assertEqual(len(supply.pessimistic), 3)

    def test_team_rockets_provides_two_psychic_dark(self) -> None:
        holder = _find_card(lambda card: card.name.startswith("Team Rocket's") and card.is_pokemon)
        supply = energy_supply(_pokemon(holder, (TEAM_ROCKETS,)), _cards())
        self.assertEqual(len(supply.pessimistic), 2)
        self.assertEqual(supply.pessimistic[0].types, frozenset({"P", "D"}))


class UnknownEnergyCorrectionTest(unittest.TestCase):
    """User correction: unknown Special Energy must not cap at one unit."""

    def test_unknown_card_widens_optimistic_supply(self) -> None:
        basic = _find_card(lambda card: card.is_basic_pokemon)
        supply = energy_supply(_pokemon(basic, (UNKNOWN_CARD_ID,)), _cards())
        self.assertTrue(supply.has_unknown)
        self.assertEqual(len(supply.pessimistic), 0)
        self.assertEqual(len(supply.optimistic), unknown_max_provision())

    def test_three_cost_attack_with_unknown_energy_is_uncertain_not_unpayable(self) -> None:
        """With a [0,1] assumption this would be definitely_not_payable — wrong."""
        cards = _cards()
        attacker_id = _find_card(
            lambda card: any(
                not attack.is_ability and len(attack.energy_cost.symbols) >= 3
                for attack in card.attacks
            )
        )
        card = cards[attacker_id]
        attack = next(
            attack
            for attack in card.attacks
            if not attack.is_ability and len(attack.energy_cost.symbols) >= 3
        )
        supply = energy_supply(_pokemon(attacker_id, (UNKNOWN_CARD_ID,)), cards)
        result = attack_payability(attack, supply)
        self.assertEqual(result.status, UNCERTAIN)
        self.assertFalse(result.exact)

    def test_uncertain_never_collapses_to_ready(self) -> None:
        """Property: readiness from unknown-only supply is never 'exact'."""
        cards = _cards()
        attacker_id = _find_card(
            lambda card: any(
                not attack.is_ability
                and attack.energy_cost.symbols
                and __import__("re").search(r"^\d+$", attack.damage or "")
                for attack in card.attacks
            )
        )
        readiness = attack_readiness(_pokemon(attacker_id, (UNKNOWN_CARD_ID,)), cards)
        self.assertFalse(readiness.ready_exact)
        if readiness.ready_optimistic:
            self.assertTrue(readiness.uncertain)


class PayabilityStatusTest(unittest.TestCase):
    def test_definitely_payable_with_matching_basics(self) -> None:
        cards = _cards()
        attacker_id = _find_card(
            lambda card: any(
                not attack.is_ability
                and attack.energy_cost.symbols
                and set(attack.energy_cost.symbols) == {"C"}
                for attack in card.attacks
            )
        )
        card = cards[attacker_id]
        attack = next(
            attack
            for attack in card.attacks
            if not attack.is_ability and set(attack.energy_cost.symbols) == {"C"}
        )
        basic_energy = _find_card(lambda c: c.is_basic_energy)
        energies = tuple(basic_energy for _ in attack.energy_cost.symbols)
        supply = energy_supply(_pokemon(attacker_id, energies), cards)
        result = attack_payability(attack, supply)
        self.assertEqual(result.status, DEFINITELY_PAYABLE)
        self.assertTrue(result.exact)
        self.assertEqual(result.shortfall_lower, 0)

    def test_definitely_not_payable_with_no_energy(self) -> None:
        cards = _cards()
        attacker_id = _find_card(
            lambda card: any(
                not attack.is_ability and len(attack.energy_cost.symbols) >= 2
                for attack in card.attacks
            )
        )
        card = cards[attacker_id]
        attack = next(
            attack
            for attack in card.attacks
            if not attack.is_ability and len(attack.energy_cost.symbols) >= 2
        )
        supply = energy_supply(_pokemon(attacker_id, ()), cards)
        result = attack_payability(attack, supply)
        self.assertEqual(result.status, DEFINITELY_NOT_PAYABLE)
        self.assertGreaterEqual(result.shortfall_upper, result.shortfall_lower)
        self.assertGreaterEqual(result.shortfall_lower, 2)


class PrizeModelTest(unittest.TestCase):
    def test_mega_ex_is_three(self) -> None:
        cards = _cards()
        mega = cards[_find_card(lambda card: card.rule == "Mega Pokémon ex")]
        self.assertEqual(base_prize_worth(mega), 3)
        self.assertEqual(mega.prize_worth, 3)
        self.assertTrue(mega.is_mega_ex)

    def test_ex_is_two(self) -> None:
        cards = _cards()
        ex = cards[_find_card(lambda card: card.rule == "Pokémon ex")]
        self.assertEqual(base_prize_worth(ex), 2)
        self.assertFalse(ex.is_mega_ex)

    def test_plain_pokemon_is_one(self) -> None:
        cards = _cards()
        plain = cards[
            _find_card(lambda card: card.is_pokemon and not card.rule)
        ]
        self.assertEqual(base_prize_worth(plain), 1)


class DamageEstimateTest(unittest.TestCase):
    def test_fixed_vs_variable(self) -> None:
        self.assertEqual(damage_estimate("120"), (120, False))
        self.assertEqual(damage_estimate("30x"), (30, True))
        self.assertEqual(damage_estimate("90+"), (90, True))
        self.assertEqual(damage_estimate(""), (0, False))

    def test_weakness_doubles(self) -> None:
        cards = _cards()
        attacker = None
        defender = None
        for card in cards.values():
            if not card.is_pokemon or not card.card_type:
                continue
            attacker_type = card.card_type.strip("{} ")
            base = max(
                (damage_estimate(a.damage)[0] for a in card.attacks if not a.is_ability),
                default=0,
            )
            if base <= 0:
                continue
            for other in cards.values():
                if other.is_pokemon and other.weakness.strip("{} ") == attacker_type:
                    attacker, defender, expected = card, other, base * 2
                    break
            if attacker:
                break
        self.assertIsNotNone(attacker, "no weakness pair found in DB")
        damage, _ = modeled_damage_vs(attacker, defender)
        self.assertEqual(damage, expected)


if __name__ == "__main__":
    unittest.main()
