from __future__ import annotations

import unittest

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PokemonStage,
    Zone,
)
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.heuristics.facts import (
    attacker_routes,
    board_pokemon,
    board_survival_facts,
    energy_cost_status,
    evolution_paths,
    legal_bench_candidates,
)


def _definition(
    card_id: int,
    name: str,
    stage: PokemonStage,
    *,
    evolves_from: str = "",
    attacks: tuple[AttackDefinition, ...] = (),
) -> CardDefinition:
    labels = {
        PokemonStage.BASIC: "Basic Pokemon",
        PokemonStage.STAGE_1: "Stage 1 Pokemon",
        PokemonStage.STAGE_2: "Stage 2 Pokemon",
    }
    return CardDefinition(
        card_id=card_id,
        name=name,
        stage_label=labels[stage],
        rule="",
        category="Pokemon",
        previous_stage=evolves_from,
        hp=100,
        card_type="R",
        weakness="",
        resistance="",
        retreat=1,
        attacks=attacks,
        pokemon_stage_value=stage,
        evolves_from=evolves_from,
        cabt_identity_fingerprint="test-catalog",
    )


def _trainer(card_id: int, name: str) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name=name,
        stage_label="Item",
        rule="",
        category="Trainer",
        previous_stage="",
        hp=None,
        card_type="",
        weakness="",
        resistance="",
        retreat=None,
        cabt_identity_fingerprint="test-catalog",
    )


def _card(card_id: int, serial: int, player: int = 0) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _pokemon(
    card_id: int,
    serial: int,
    *,
    energies: list[int] | None = None,
    appeared: bool = False,
    player: int = 0,
) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": 100,
        "maxHp": 100,
        "appearThisTurn": appeared,
        "energies": energies or [],
        "energyCards": [],
        "tools": [],
        "preEvolution": [],
    }


def _player(
    *,
    active: list[dict | None] | None = None,
    bench: list[dict | None] | None = None,
    hand: list[dict | None] | None = None,
) -> dict:
    return {
        "active": active or [],
        "bench": bench or [],
        "benchMax": 5,
        "hand": hand,
        "handCount": len(hand or ()),
        "deckCount": 30,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _observation(
    *,
    active: list[dict | None],
    bench: list[dict | None],
    hand: list[dict | None] | None = None,
    options: list[dict] | None = None,
) -> dict:
    observation = {
        "current": {
            "turn": 2,
            "turnActionCount": 0,
            "yourIndex": 0,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": -1,
            "stadium": [],
            "looking": None,
            "players": [
                _player(active=active, bench=bench, hand=hand),
                _player(hand=None),
            ],
        }
    }
    if options is not None:
        observation["select"] = {
            "type": 0,
            "context": 0,
            "minCount": 1,
            "maxCount": 1,
            "remainDamageCounter": 0,
            "remainEnergyCost": 0,
            "contextCard": None,
            "effect": None,
            "deck": None,
            "option": options,
        }
    return observation


class DeterministicFactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = {
            100: _definition(
                100,
                "Embercub",
                PokemonStage.BASIC,
                attacks=(
                    AttackDefinition(
                        name="Scratch",
                        cost="{C}",
                        damage="10",
                        effect="",
                        attack_id=1000,
                        card_id=100,
                        cost_types=(EnergyType.COLORLESS,),
                        base_damage=10,
                    ),
                ),
            ),
            101: _definition(
                101,
                "Flarelion",
                PokemonStage.STAGE_1,
                evolves_from="Embercub",
                attacks=(
                    AttackDefinition(
                        name="Flare",
                        cost="{R}{C}",
                        damage="60",
                        effect="",
                        attack_id=1001,
                        card_id=101,
                        cost_types=(
                            EnergyType.FIRE,
                            EnergyType.COLORLESS,
                        ),
                        base_damage=60,
                    ),
                ),
            ),
            102: _definition(
                102,
                "Other Flarelion",
                PokemonStage.STAGE_1,
                evolves_from="Embercub",
            ),
            103: _definition(
                103,
                "Inferno King",
                PokemonStage.STAGE_2,
                evolves_from="Flarelion",
            ),
            200: _definition(
                200,
                "Benchling",
                PokemonStage.BASIC,
            ),
            900: _trainer(900, "Potion"),
        }
        cls.card_index = build_card_definition_index(cls.cards)
        cls.link_index = build_definition_link_index(cls.card_index)

    def _parse(self, observation: dict):
        return parse_observation(
            observation,
            definition_index=self.link_index,
        )

    def test_board_and_survival_facts_preserve_hidden_occupancy(self) -> None:
        parsed = self._parse(
            _observation(
                active=[_pokemon(100, 1)],
                bench=[None, _pokemon(200, 2)],
            )
        )

        visible = board_pokemon(parsed)
        self.assertEqual(
            [
                (entry.position.zone, entry.position.index, entry.pokemon.card_id)
                for entry in visible
            ],
            [(Zone.ACTIVE, 0, 100), (Zone.BENCH, 1, 200)],
        )
        survival = board_survival_facts(parsed)
        assert survival is not None
        self.assertEqual(survival.bench_occupied, 2)
        self.assertEqual(survival.visible_bench, 1)
        self.assertFalse(survival.active_loss_ends_board)

    def test_energy_matching_reserves_typed_energy_before_colorless(self) -> None:
        ready = energy_cost_status(
            (EnergyType.FIRE, EnergyType.COLORLESS),
            (EnergyType.FIRE, EnergyType.DARKNESS),
        )
        self.assertTrue(ready.is_ready)
        self.assertEqual(ready.unmet_units, ())

        missing = energy_cost_status(
            (EnergyType.FIRE, EnergyType.FIRE),
            (EnergyType.FIRE, EnergyType.DARKNESS),
        )
        self.assertFalse(missing.is_ready)
        self.assertEqual(missing.minimum_additional_units, 1)
        self.assertEqual(missing.unmet_units, (EnergyType.FIRE,))

    def test_unknown_future_energy_produces_bounds_not_a_false_fact(self) -> None:
        status = energy_cost_status(
            (EnergyType.FIRE,),
            (99,),
        )
        self.assertIsNone(status.is_ready)
        self.assertEqual(status.minimum_additional_units, 0)
        self.assertEqual(status.maximum_additional_units, 1)
        self.assertIsNone(status.unmet_units)

    def test_evolution_paths_are_restricted_to_the_supplied_pool(self) -> None:
        paths = evolution_paths(
            self.card_index,
            100,
            allowed_card_ids={101, 103},
        )
        self.assertEqual(
            [path.card_ids for path in paths],
            [(100, 101), (100, 101, 103)],
        )
        target_only = evolution_paths(
            self.card_index,
            100,
            allowed_card_ids={101, 102, 103},
            target_card_ids={103},
        )
        self.assertEqual(
            [path.card_ids for path in target_only],
            [(100, 101, 103)],
        )

    def test_attacker_routes_keep_requirements_separate(self) -> None:
        parsed = self._parse(
            _observation(
                active=[_pokemon(100, 1, energies=[2])],
                bench=[],
            )
        )
        routes = attacker_routes(
            parsed,
            self.card_index,
            allowed_evolution_card_ids={101, 103},
        )
        self.assertEqual(
            [
                (
                    route.attack_card_id,
                    route.evolution_steps,
                    route.energy.minimum_additional_units,
                    route.requires_promotion,
                )
                for route in routes
            ],
            [(100, 0, 0, False), (101, 1, 1, False)],
        )

    def test_legal_bench_candidates_filter_offered_play_options(self) -> None:
        parsed = self._parse(
            _observation(
                active=[_pokemon(100, 1)],
                bench=[],
                hand=[_card(200, 2), _card(900, 3)],
                options=[
                    {"type": 7, "index": 0},
                    {"type": 7, "index": 1},
                    {"type": 14},
                ],
            )
        )
        candidates = legal_bench_candidates(parsed, self.card_index)
        self.assertEqual(
            [
                (
                    candidate.choice_index,
                    candidate.hand_index,
                    candidate.card_id,
                    candidate.runtime_card.serial
                    if candidate.runtime_card is not None
                    else None,
                )
                for candidate in candidates
            ],
            [(0, 0, 200, 2)],
        )


if __name__ == "__main__":
    unittest.main()
