from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.effects.schema import RawEffectRecord, compile_effect
from pokemon_tcg_ai.heuristics import (
    ActionKind,
    DeckProfileBuildError,
    MechanicRole,
    OutcomeNature,
    ResourceConsumption,
    SemanticTimepoint,
    build_deck_profile,
    compile_intrinsic_action_templates,
)
from pokemon_tcg_ai.heuristics.knowledge import ActionWindow
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import AttackDefinition, CardDefinition

from tests import ROOT


CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"
TOURNAMENT_DECKS = ROOT / "configs" / "decks" / "tournaments"


def _basic_energy(card_id: int = 2) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name="Test Energy",
        stage_label="Basic Energy",
        rule="",
        category="Energy",
        previous_stage="",
        hp=None,
        card_type="P",
        weakness="",
        resistance="",
        retreat=None,
    )


def _opaque_pokemon(card_id: int = 1) -> CardDefinition:
    attack_id = 900
    effect = compile_effect(
        RawEffectRecord(
            row_number=1,
            card_id=card_id,
            card_name="Opaque Test",
            source_kind="attack",
            component_name="Unresolved Attack",
            component_index=0,
            attack_id=attack_id,
            raw_text="Resolve this card according to Appendix Z.",
        )
    ).effect
    attack = AttackDefinition(
        name="Unresolved Attack",
        cost="{P}",
        damage="",
        effect=effect.raw_text,
        attack_id=attack_id,
        card_id=card_id,
        component_index=0,
        cost_types=(),
        semantic_effects=(effect,),
    )
    return CardDefinition(
        card_id=card_id,
        name="Opaque Test",
        stage_label="Basic Pokemon",
        rule="",
        category="Pokemon",
        previous_stage="",
        hp=100,
        card_type="P",
        weakness="",
        resistance="",
        retreat=1,
        attacks=(attack,),
    )


def _partial_pokemon(card_id: int = 3) -> CardDefinition:
    attack_id = 901
    effect = compile_effect(
        RawEffectRecord(
            row_number=1,
            card_id=card_id,
            card_name="Partial Test",
            source_kind="attack",
            component_name="Partially Understood Attack",
            component_index=0,
            attack_id=attack_id,
            raw_text=(
                "Draw 3 cards. Resolve this attack according to Appendix Z."
            ),
        )
    ).effect
    attack = AttackDefinition(
        name="Partially Understood Attack",
        cost="{P}",
        damage="",
        effect=effect.raw_text,
        attack_id=attack_id,
        card_id=card_id,
        component_index=0,
        semantic_effects=(effect,),
    )
    return CardDefinition(
        card_id=card_id,
        name="Partial Test",
        stage_label="Basic Pokemon",
        rule="",
        category="Pokemon",
        previous_stage="",
        hp=100,
        card_type="P",
        weakness="",
        resistance="",
        retreat=1,
        attacks=(attack,),
    )


class DeckProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(CARD_DATA)
        cls.definition_links = build_definition_link_index(cls.cards)

    def test_every_validated_tournament_deck_builds_an_inspectable_profile(
        self,
    ) -> None:
        paths = sorted(TOURNAMENT_DECKS.glob("*.csv"))
        self.assertGreaterEqual(len(paths), 100)

        for path in paths:
            with self.subTest(deck=path.name):
                deck = load_deck(path)
                profile = build_deck_profile(deck, self.definition_links)
                self.assertEqual(sum(profile.card_counts.values()), 60)
                self.assertTrue(profile.deck_fingerprint)
                self.assertTrue(profile.definition_fingerprint)
                self.assertTrue(profile.profile_fingerprint)
                self.assertTrue(profile.cards)
                self.assertEqual(
                    profile.card_counts,
                    dict(sorted(profile.card_counts.items())),
                )

    def test_structurally_different_decks_produce_different_facts(self) -> None:
        no_evolution = build_deck_profile(
            load_deck(TOURNAMENT_DECKS / "022_basic-box-m.csv"),
            self.definition_links,
        )
        deep_evolution = build_deck_profile(
            load_deck(TOURNAMENT_DECKS / "024_mega-venusaur-ex.csv"),
            self.definition_links,
        )
        control = build_deck_profile(
            load_deck(
                TOURNAMENT_DECKS / "068_iron-thorns-crustle.csv"
            ),
            self.definition_links,
        )

        self.assertEqual(len(no_evolution.evolution_graph.edges), 0)
        self.assertGreaterEqual(len(deep_evolution.evolution_graph.edges), 5)
        self.assertNotEqual(
            no_evolution.profile_fingerprint,
            deep_evolution.profile_fingerprint,
        )
        self.assertNotEqual(
            len(control.attack_blueprints),
            len(deep_evolution.attack_blueprints),
        )
        self.assertTrue(no_evolution.energy_supply)
        self.assertTrue(deep_evolution.search_access)

    def test_deck_fingerprint_is_multiset_based_and_definition_sensitive(
        self,
    ) -> None:
        deck = load_deck(TOURNAMENT_DECKS / "001_dragapult-ex.csv")
        forward = build_deck_profile(deck, self.definition_links)
        reverse = build_deck_profile(tuple(reversed(deck)), self.definition_links)

        self.assertEqual(forward.deck_fingerprint, reverse.deck_fingerprint)
        self.assertEqual(
            forward.profile_fingerprint,
            reverse.profile_fingerprint,
        )

        used_card_id = deck[0]
        changed_cards = dict(self.cards)
        changed_cards[used_card_id] = replace(
            changed_cards[used_card_id],
            expansion=changed_cards[used_card_id].expansion + "-changed",
        )
        changed = build_deck_profile(deck, changed_cards)
        self.assertNotEqual(
            forward.definition_fingerprint,
            changed.definition_fingerprint,
        )
        self.assertNotEqual(
            forward.profile_fingerprint,
            changed.profile_fingerprint,
        )

    def test_profile_fingerprint_tracks_ontology_and_schema_versions(
        self,
    ) -> None:
        deck = load_deck(TOURNAMENT_DECKS / "001_dragapult-ex.csv")
        baseline = build_deck_profile(deck, self.definition_links)

        with patch(
            "pokemon_tcg_ai.heuristics.deck_profile."
            "MECHANIC_ONTOLOGY_VERSION",
            "mechanic-role.test-next",
        ):
            changed_ontology = build_deck_profile(
                deck,
                self.definition_links,
            )
        with patch(
            "pokemon_tcg_ai.heuristics.deck_profile."
            "DECK_PROFILE_SCHEMA_VERSION",
            "deck-profile.test-next",
        ):
            changed_schema = build_deck_profile(deck, self.definition_links)

        self.assertNotEqual(
            baseline.profile_fingerprint,
            changed_ontology.profile_fingerprint,
        )
        self.assertNotEqual(
            baseline.profile_fingerprint,
            changed_schema.profile_fingerprint,
        )

    def test_attack_blueprint_retains_conditions_and_randomness(self) -> None:
        pokemon_id = 113
        energy_id = next(
            card.card_id
            for card in self.cards.values()
            if card.is_basic_energy
        )
        profile = build_deck_profile(
            [pokemon_id] * 4 + [energy_id] * 56,
            self.definition_links,
        )
        blueprint = next(
            blueprint
            for blueprint in profile.attack_blueprints
            if blueprint.attack_id == 142
        )

        self.assertTrue(
            any(
                hint.startswith("condition:")
                for hint in blueprint.setup_requirements
            )
        )
        self.assertTrue(
            any(
                hint.startswith("random:")
                for hint in blueprint.setup_requirements
            )
        )
        self.assertIn(
            MechanicRole.ATTACK_SCALING,
            blueprint.mechanic_roles,
        )

        template = next(
            template
            for template in profile.action_templates
            if template.source_component == blueprint.source_component
        )
        self.assertEqual(template.action_kind, ActionKind.ATTACK)
        self.assertEqual(template.outcome.nature, OutcomeNature.STOCHASTIC)
        self.assertEqual(template.outcome.branch_coverage, 1.0)
        self.assertTrue(
            all(
                branch.probability is not None
                and branch.probability.is_exact
                for branch in template.outcome.branches
            )
        )
        self.assertTrue(
            any(
                requirement.code == "attached_attack_energy"
                and requirement.consumption == ResourceConsumption.REUSABLE
                for requirement in template.prerequisites
            )
        )
        self.assertIn(ActionWindow.ATTACK, template.window_footprint.consumed)
        self.assertEqual(
            template.timing.earliest,
            SemanticTimepoint.ATTACK_RESOLUTION,
        )
        self.assertEqual(template.timing.latest, template.timing.earliest)

    def test_intrinsic_rule_templates_cover_cabt_action_families(self) -> None:
        by_kind = {
            template.action_kind: template
            for template in compile_intrinsic_action_templates()
        }
        for kind in (
            ActionKind.ATTACH,
            ActionKind.EVOLVE,
            ActionKind.RETREAT,
            ActionKind.BENCH,
            ActionKind.ATTACK,
            ActionKind.SELECT_TARGET,
            ActionKind.SELECT_RESOURCE,
            ActionKind.PAY_COST,
            ActionKind.END_TURN,
            ActionKind.UNKNOWN,
        ):
            self.assertIn(kind, by_kind)
        self.assertEqual(
            by_kind[ActionKind.UNKNOWN].outcome.nature,
            OutcomeNature.UNKNOWN,
        )

    def test_pokemon_item_is_a_valid_evolution_root_and_prize_liability(
        self,
    ) -> None:
        fossil_id = 1136
        evolution_id = 503
        energy_id = next(
            card.card_id
            for card in self.cards.values()
            if card.is_basic_energy
        )
        profile = build_deck_profile(
            [fossil_id] * 4
            + [evolution_id] * 4
            + [energy_id] * 52,
            self.definition_links,
        )

        self.assertIn(
            (fossil_id, evolution_id),
            profile.evolution_graph.paths_to(evolution_id),
        )
        self.assertIn(
            fossil_id,
            {
                liability.card_id
                for liability in profile.prize_liabilities
            },
        )

    def test_opaque_component_remains_visible_and_blocks_pruning(self) -> None:
        pokemon = _opaque_pokemon()
        energy = _basic_energy()
        deck = [pokemon.card_id] * 4 + [energy.card_id] * 56

        profile = build_deck_profile(
            deck,
            {pokemon.card_id: pokemon, energy.card_id: energy},
        )
        attack = pokemon.attacks[0]
        reference = attack.component_reference
        assert reference is not None

        self.assertTrue(profile.has_unknown_capabilities)
        self.assertFalse(profile.semantics_complete)
        self.assertFalse(profile.component_semantics_complete(reference))
        self.assertEqual(len(profile.attack_blueprints), 1)
        self.assertTrue(
            profile.attack_blueprints[0].has_unknown_semantics
        )
        self.assertEqual(
            profile.attack_blueprints[0].semantic_confidence,
            0.0,
        )
        self.assertIn(
            MechanicRole.UNKNOWN_EFFECT,
            profile.attack_blueprints[0].mechanic_roles,
        )
        unknown_source = profile.sources_for_role(
            MechanicRole.UNKNOWN_EFFECT
        )
        self.assertEqual(
            {source.source_component for source in unknown_source},
            {reference},
        )
        self.assertTrue(
            any(
                diagnostic.code == "unknown_component_semantics"
                for diagnostic in profile.diagnostics
            )
        )

    def test_partial_attack_retains_known_confidence_and_unknown_flag(
        self,
    ) -> None:
        pokemon = _partial_pokemon()
        energy = _basic_energy()
        profile = build_deck_profile(
            [pokemon.card_id] * 4 + [energy.card_id] * 56,
            {pokemon.card_id: pokemon, energy.card_id: energy},
        )
        blueprint = profile.attack_blueprints[0]

        self.assertTrue(blueprint.has_unknown_semantics)
        self.assertAlmostEqual(blueprint.semantic_confidence, 0.65)
        self.assertIn(MechanicRole.DRAW, blueprint.mechanic_roles)
        self.assertIn(MechanicRole.UNKNOWN_EFFECT, blueprint.mechanic_roles)

    def test_invalid_deck_is_rejected_before_analysis(self) -> None:
        with self.assertRaises(DeckProfileBuildError) as raised:
            build_deck_profile([1, 2, 3], self.definition_links)

        self.assertTrue(
            any("expected 60" in error for error in raised.exception.errors)
        )


if __name__ == "__main__":
    unittest.main()
