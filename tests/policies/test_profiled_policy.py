from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pokemon_tcg_ai.policies.base import PolicyError
from pokemon_tcg_ai.policies.profile_synthesis import (
    deck_content_fingerprint,
)
from pokemon_tcg_ai.policies.profiled import (
    POLICY_LIBRARY_ENV,
    PolicyProfileNotFoundError,
    ProfiledArchetypePolicy,
)

from tests import ROOT


CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"


class ProfiledPolicyResolutionErrorTest(unittest.TestCase):
    """Resolution failures need no card database to exercise."""

    def test_missing_policy_raises_with_fingerprint(self) -> None:
        deck = [1] * 60
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PolicyProfileNotFoundError) as caught:
                ProfiledArchetypePolicy(
                    deck=deck,
                    cards={},
                    seed=0,
                    seat=0,
                    policy_dir=tmp,
                )
        self.assertIn(deck_content_fingerprint(deck), str(caught.exception))
        self.assertIn("generate_deck_policies", str(caught.exception))

    def test_env_var_override_is_consulted(self) -> None:
        deck = [1] * 60
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {POLICY_LIBRARY_ENV: tmp}):
                with self.assertRaises(PolicyProfileNotFoundError) as caught:
                    ProfiledArchetypePolicy(
                        deck=deck,
                        cards={},
                        seed=0,
                        seat=0,
                    )
        self.assertIn(tmp, str(caught.exception))


class ProfiledPolicyArtifactTest(unittest.TestCase):
    """End-to-end resolution against a freshly synthesized artifact."""

    @classmethod
    def setUpClass(cls) -> None:
        if not CARD_DATA.is_file():
            raise unittest.SkipTest("data/EN_Card_Data.csv not present locally")
        from pokemon_tcg_ai.card_db import load_card_db
        from pokemon_tcg_ai.policies.profile_synthesis import (
            artifact_to_payload,
            build_meta_benchmarks,
            synthesize_deck_policy,
        )
        from pokemon_tcg_ai.search.deck_profiles import (
            build_deck_variant_profile,
        )
        from pokemon_tcg_ai.search.posterior import (
            load_validated_deck_library,
        )

        cls.cards = load_card_db(CARD_DATA)
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            cls.cards,
        )
        deck, _, path, stem = library.entries[0]
        cls.deck = deck
        cls.stem = stem
        variants = {}
        for entry_deck, _, _, _ in library.entries:
            fingerprint = deck_content_fingerprint(entry_deck)
            variants[fingerprint] = build_deck_variant_profile(
                entry_deck,
                cls.cards,
                deck_fingerprint=fingerprint,
            )
        meta = build_meta_benchmarks(variants, cls.cards)
        fingerprint = deck_content_fingerprint(deck)
        cls.fingerprint = fingerprint
        artifact = synthesize_deck_policy(
            deck,
            cls.cards,
            deck_file=str(path),
            display_name=stem,
            archetype_slug=stem,
            meta=meta,
            variant=variants[fingerprint],
        )
        cls.payload = artifact_to_payload(artifact)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.policy_dir = Path(cls.tmp.name)
        (cls.policy_dir / f"{stem}.policy.json").write_text(
            json.dumps(cls.payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_resolves_and_constructs_for_tournament_deck(self) -> None:
        policy = ProfiledArchetypePolicy(
            deck=self.deck,
            cards=self.cards,
            seed=0,
            seat=0,
            policy_dir=self.policy_dir,
        )
        self.assertEqual(
            policy.policy_path.name, f"{self.stem}.policy.json"
        )
        self.assertTrue(policy.profile.attacker_ids)
        self.assertEqual(policy.name, "profiled")

    def test_manifest_lookup_resolves_first(self) -> None:
        manifest = {
            "policies": {
                self.fingerprint: {
                    "policy_file": f"{self.stem}.policy.json",
                }
            }
        }
        (self.policy_dir / "manifest.json").write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )
        try:
            policy = ProfiledArchetypePolicy(
                deck=self.deck,
                cards=self.cards,
                seed=0,
                seat=0,
                policy_dir=self.policy_dir,
            )
            self.assertEqual(
                policy.policy_path.name, f"{self.stem}.policy.json"
            )
        finally:
            (self.policy_dir / "manifest.json").unlink()

    def test_fingerprint_mismatch_is_rejected(self) -> None:
        other_deck = list(self.deck)
        swap_id = next(
            card_id
            for card_id in sorted(self.cards)
            if card_id not in set(self.deck)
        )
        other_deck[0] = swap_id
        manifest = {
            "policies": {
                # Point the wrong deck at this artifact to hit the guard.
                deck_content_fingerprint(other_deck): {
                    "policy_file": f"{self.stem}.policy.json",
                }
            }
        }
        (self.policy_dir / "manifest.json").write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )
        try:
            with self.assertRaises(PolicyError):
                ProfiledArchetypePolicy(
                    deck=other_deck,
                    cards=self.cards,
                    seed=0,
                    seat=0,
                    policy_dir=self.policy_dir,
                )
        finally:
            (self.policy_dir / "manifest.json").unlink()


if __name__ == "__main__":
    unittest.main()
