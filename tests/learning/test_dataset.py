from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pokemon_tcg_ai.learning import (
    CandidateFeatures,
    DatasetValidationError,
    LearningDataset,
    PolicyExample,
    SparseFeatures,
    ValueExample,
    build_dataset_manifest,
    canonical_json,
    dataset_jsonl,
    encode_deck_profile,
    freeze_dataset,
    load_frozen_dataset,
    parse_dataset_jsonl,
)


def _policy_example() -> PolicyExample:
    return PolicyExample(
        example_id="policy-1",
        group_id="match-1",
        deck_fingerprint="deck-a",
        context=SparseFeatures.from_mapping(
            {"deck.capability.present.gust": 1.0}
        ),
        candidates=(
            CandidateFeatures(
                candidate_id="hold",
                features=SparseFeatures.from_mapping(
                    {"candidate.role.preserve": 1.0}
                ),
            ),
            CandidateFeatures(
                candidate_id="gust",
                features=SparseFeatures.from_mapping(
                    {"candidate.role.gust": 1.0}
                ),
            ),
        ),
        target_probabilities=(("hold", 0.1), ("gust", 0.9)),
        trace_fingerprint="trace-a",
    )


def _value_example() -> ValueExample:
    return ValueExample(
        example_id="value-1",
        group_id="match-2",
        deck_fingerprint="deck-b",
        features=SparseFeatures.from_mapping(
            {"state.prize_route_progress": 0.75},
            missing=("state.opponent_hand_quality",),
        ),
        target_utility=0.5,
        terminal_outcome=1.0,
        phase="midgame",
    )


class FrozenDatasetTest(unittest.TestCase):
    def test_jsonl_and_manifest_round_trip_deterministically(self) -> None:
        dataset = LearningDataset(
            policy_examples=(_policy_example(),),
            value_examples=(_value_example(),),
        )
        text = dataset_jsonl(dataset)
        parsed = parse_dataset_jsonl(text)

        self.assertEqual(parsed, dataset)
        self.assertEqual(dataset_jsonl(parsed), text)
        self.assertEqual(
            build_dataset_manifest(parsed, jsonl_text=text),
            build_dataset_manifest(dataset, jsonl_text=text),
        )

        with tempfile.TemporaryDirectory() as directory:
            jsonl_path = Path(directory) / "examples.jsonl"
            manifest_path = Path(directory) / "manifest.json"
            manifest = freeze_dataset(
                jsonl_path,
                dataset,
                manifest_path=manifest_path,
            )
            loaded = load_frozen_dataset(
                jsonl_path,
                manifest_path=manifest_path,
            )

            self.assertEqual(loaded, dataset)
            self.assertEqual(
                json.loads(manifest_path.read_text()),
                manifest.to_data(),
            )

    def test_record_tampering_and_duplicates_are_rejected(self) -> None:
        dataset = LearningDataset(policy_examples=(_policy_example(),))
        text = dataset_jsonl(dataset)
        record = json.loads(text)
        record["payload"]["weight"] = 7.0
        tampered = canonical_json(record) + "\n"

        with self.assertRaisesRegex(
            DatasetValidationError,
            "fingerprint mismatch",
        ):
            parse_dataset_jsonl(tampered)
        with self.assertRaisesRegex(
            DatasetValidationError,
            "duplicate learning example ID",
        ):
            parse_dataset_jsonl(text + text)

    def test_manifest_detects_exact_shard_changes(self) -> None:
        dataset = LearningDataset(
            policy_examples=(_policy_example(),),
            value_examples=(_value_example(),),
        )
        with tempfile.TemporaryDirectory() as directory:
            jsonl_path = Path(directory) / "examples.jsonl"
            manifest = freeze_dataset(jsonl_path, dataset)
            jsonl_path.write_text(
                "\n" + jsonl_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                DatasetValidationError,
                "frozen manifest",
            ):
                load_frozen_dataset(jsonl_path, manifest=manifest)

    def test_deck_encoding_is_structural_not_identity_based(self) -> None:
        card = SimpleNamespace(
            card_id=1,
            category="Pokemon",
            stage_label="Basic Pokemon",
        )
        attack = SimpleNamespace(
            printed_energy_cost=("P",),
            printed_copies=4,
            base_damage=60,
            has_unknown_semantics=False,
        )
        role = SimpleNamespace(value="gust")
        source = SimpleNamespace(
            role=role,
            printed_copies=2,
        )
        energy_type = SimpleNamespace(value="psychic")
        energy = SimpleNamespace(
            energy_type=energy_type,
            printed_copies=8,
        )
        liability = SimpleNamespace(
            total_printed_prizes=2,
            prizes_each=1,
        )

        def profile(identity: str) -> SimpleNamespace:
            return SimpleNamespace(
                deck_fingerprint=identity,
                profile_fingerprint="profile-" + identity,
                cards=(card,),
                card_counts={1: 60},
                attack_blueprints=(attack,),
                capability_sources=(source,),
                energy_supply=(energy,),
                prize_liabilities=(liability,),
                evolution_graph=SimpleNamespace(edges=()),
                unknown_capabilities=(),
            )

        first = encode_deck_profile(profile("deck-a"))
        second = encode_deck_profile(profile("deck-b"))

        self.assertEqual(first, second)
        self.assertFalse(
            any("fingerprint" in name for name, _ in first.values)
        )


if __name__ == "__main__":
    unittest.main()
