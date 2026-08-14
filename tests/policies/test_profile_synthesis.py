from __future__ import annotations

import json
import unittest

from pokemon_tcg_ai.policies.archetype_notebooks import ArchetypeProfile
from pokemon_tcg_ai.policies.profile_synthesis import (
    artifact_to_payload,
    deck_content_fingerprint,
    parse_policy_payload,
    profile_from_payload,
    profile_to_payload,
    render_plan_markdown,
    validate_plan_graph,
)

from tests import ROOT


CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"
TOURNAMENT_DECKS = ROOT / "configs" / "decks" / "tournaments"


class ProfilePayloadRoundTripTest(unittest.TestCase):
    def test_profile_round_trips_through_json(self) -> None:
        profile = ArchetypeProfile(
            preferred_active={121: 950, 235: 850},
            preferred_bench={119: 950, 120: 800},
            card_priority={119: 900, 2: 700},
            play_priority={1079: 940},
            attach_priority={121: 700},
            attack_priority={154: 900, 153: 650},
            keep_priority={121: 950},
            attacker_ids=frozenset({119, 120, 121}),
            setup_ids=frozenset({119, 120, 121}),
            energy_card_ids=frozenset({2, 5}),
            go_first=False,
            low_deck_threshold=10,
        )
        payload = json.loads(json.dumps(profile_to_payload(profile)))
        restored = profile_from_payload(payload)
        self.assertEqual(restored, profile)

    def test_fingerprint_is_order_independent(self) -> None:
        deck = [5] * 20 + [1] * 30 + [9] * 10
        shuffled = [9, 1, 5] * 10 + [1] * 20 + [5] * 10
        self.assertEqual(len(deck), len(shuffled))
        self.assertEqual(
            deck_content_fingerprint(deck),
            deck_content_fingerprint(shuffled),
        )
        self.assertNotEqual(
            deck_content_fingerprint(deck),
            deck_content_fingerprint([5] * 21 + [1] * 29 + [9] * 10),
        )


class SynthesisCorpusTest(unittest.TestCase):
    """Corpus-wide contracts over every validated tournament deck."""

    @classmethod
    def setUpClass(cls) -> None:
        if not CARD_DATA.is_file():
            raise unittest.SkipTest("data/EN_Card_Data.csv not present locally")
        from pokemon_tcg_ai.card_db import load_card_db
        from pokemon_tcg_ai.policies.profile_synthesis import (
            build_meta_benchmarks,
        )
        from pokemon_tcg_ai.search.deck_profiles import (
            build_deck_variant_profile,
        )
        from pokemon_tcg_ai.search.posterior import (
            load_validated_deck_library,
        )

        cls.cards = load_card_db(CARD_DATA)
        cls.library = load_validated_deck_library(TOURNAMENT_DECKS, cls.cards)
        cls.variants = {}
        cls.decks = {}
        for deck, _, path, stem in cls.library.entries:
            fingerprint = deck_content_fingerprint(deck)
            cls.variants[fingerprint] = build_deck_variant_profile(
                deck,
                cls.cards,
                deck_fingerprint=fingerprint,
            )
            cls.decks[stem] = (deck, fingerprint)
        cls.meta = build_meta_benchmarks(cls.variants, cls.cards)

    def _synthesize(self, stem: str):
        from pokemon_tcg_ai.policies.profile_synthesis import (
            synthesize_deck_policy,
        )

        deck, fingerprint = self.decks[stem]
        return synthesize_deck_policy(
            deck,
            self.cards,
            deck_file=f"configs/decks/tournaments/{stem}.csv",
            display_name=stem,
            archetype_slug=stem,
            meta=self.meta,
            variant=self.variants[fingerprint],
        )

    def test_library_covers_the_tournament_corpus(self) -> None:
        self.assertGreaterEqual(len(self.library.entries), 100)
        self.assertEqual(self.library.skipped, ())

    def test_fingerprint_matches_deck_profile_on_tournament_deck(self) -> None:
        from pokemon_tcg_ai.heuristics.deck_profile import build_deck_profile

        stem = sorted(self.decks)[0]
        deck, fingerprint = self.decks[stem]
        profile = build_deck_profile(deck, self.cards)
        self.assertEqual(fingerprint, profile.deck_fingerprint)

    def test_synthesis_is_deterministic(self) -> None:
        stem = sorted(self.decks)[0]
        first = self._synthesize(stem)
        second = self._synthesize(stem)
        dump = lambda artifact: json.dumps(  # noqa: E731
            artifact_to_payload(artifact),
            sort_keys=True,
        )
        self.assertEqual(dump(first), dump(second))
        self.assertEqual(
            render_plan_markdown(first, self.cards),
            render_plan_markdown(second, self.cards),
        )

    def test_payload_parses_back_to_an_equivalent_artifact(self) -> None:
        stem = sorted(self.decks)[0]
        artifact = self._synthesize(stem)
        payload = json.loads(json.dumps(artifact_to_payload(artifact)))
        restored = parse_policy_payload(payload)
        self.assertEqual(
            artifact_to_payload(restored),
            artifact_to_payload(artifact),
        )

    def test_every_tournament_deck_yields_a_valid_policy(self) -> None:
        for stem in sorted(self.decks):
            with self.subTest(stem):
                deck, fingerprint = self.decks[stem]
                artifact = self._synthesize(stem)
                deck_ids = frozenset(deck)
                profile = artifact.profile

                for field_name in (
                    "preferred_active",
                    "preferred_bench",
                    "card_priority",
                    "play_priority",
                    "attach_priority",
                    "keep_priority",
                ):
                    weights = getattr(profile, field_name)
                    self.assertLessEqual(
                        set(weights),
                        deck_ids,
                        f"{field_name} references cards outside the deck",
                    )
                for field_name in (
                    "attacker_ids",
                    "setup_ids",
                    "energy_card_ids",
                ):
                    self.assertLessEqual(
                        frozenset(getattr(profile, field_name)),
                        deck_ids,
                    )

                self.assertTrue(profile.attacker_ids)
                for card_id in profile.attacker_ids:
                    self.assertTrue(
                        self.cards[card_id].can_be_pokemon_in_play,
                        f"attacker id {card_id} cannot sit in play",
                    )
                rankable_attack_ids = {
                    attack.attack_id
                    for card_id in deck_ids
                    for attack in self.cards[card_id].attacks
                    if attack.attack_id is not None
                    and (
                        card_id in profile.attacker_ids
                        # Tools may grant attacks without being attackers.
                        or not self.cards[card_id].can_be_pokemon_in_play
                    )
                }
                self.assertLessEqual(
                    set(profile.attack_priority),
                    rankable_attack_ids,
                    "attack_priority must only rank attacker or granted "
                    "attacks",
                )

                for card_id in profile.setup_ids:
                    self.assertTrue(
                        self.cards[card_id].can_be_pokemon_in_play,
                        f"setup id {card_id} is not a board Pokemon",
                    )
                deck_energy = {
                    card_id
                    for card_id in deck_ids
                    if self.cards[card_id].is_energy
                }
                self.assertEqual(profile.energy_card_ids, deck_energy)

                self.assertEqual(
                    validate_plan_graph(artifact.plan_graph),
                    (),
                )
                self.assertEqual(
                    artifact.provenance["deck_fingerprint"],
                    fingerprint,
                )
                for section in (
                    "win_conditions",
                    "meta_benchmarks",
                    "prize_trade",
                    "engines",
                    "energy",
                    "setup",
                    "attackers",
                    "risks",
                ):
                    self.assertIn(section, artifact.analysis)
                self.assertTrue(artifact.analysis["attackers"])

    def test_markdown_renders_for_a_control_style_deck(self) -> None:
        control_stems = [
            stem
            for stem, (_, fingerprint) in sorted(self.decks.items())
            if self.variants[fingerprint].family_id == "family:control"
        ]
        stem = control_stems[0] if control_stems else sorted(self.decks)[0]
        artifact = self._synthesize(stem)
        rendered = render_plan_markdown(artifact, self.cards)
        self.assertIn("## Plan paths", rendered)
        self.assertIn("## Risks", rendered)
        if control_stems:
            self.assertFalse(artifact.profile.go_first)


if __name__ == "__main__":
    unittest.main()
