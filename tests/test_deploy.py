"""Deploy manifest + v1 behavior fingerprint + propensity semantics tests."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.actions import ActionKind, ActionOption
from pokemon_tcg_ai.features_registry import FeatureVector
from pokemon_tcg_ai.policies import (
    ActionSelector,
    EncodedDecision,
    LinearPolicy,
    load_deploy_manifest,
    v1_behavior_fingerprint,
)
from pokemon_tcg_ai.policies.base import (
    PROPENSITY_DETERMINISTIC,
    PROPENSITY_INITIAL_DISTRIBUTION,
    PROPENSITY_SINGLE_DRAW,
)
from pokemon_tcg_ai.policies.deploy import V1_BEHAVIOR_MODULES, file_sha256


ROOT = Path(__file__).resolve().parents[1]


class FingerprintTest(unittest.TestCase):
    def test_covers_complete_fallback_behavior_surface(self) -> None:
        fp = v1_behavior_fingerprint(
            ROOT / "configs/features/v1_state.txt",
            ROOT / "configs/features/v1_action.txt",
        )
        files = fp["files"]
        expected = {
            "pokemon_tcg_ai/policy.py",
            "pokemon_tcg_ai/policies/lexicographic.py",
            "pokemon_tcg_ai/policies/selection.py",
            "pokemon_tcg_ai/policies/base.py",
            "pokemon_tcg_ai/policies/encoding.py",
            "pokemon_tcg_ai/features.py",
            "pokemon_tcg_ai/features_registry.py",
            "pokemon_tcg_ai/actions.py",
            "pokemon_tcg_ai/state.py",
            "pokemon_tcg_ai/card_db.py",
            "pokemon_tcg_ai/effects.py",
            "pokemon_tcg_ai/models.py",
            "configs/features/v1_state.txt",
            "configs/features/v1_action.txt",
        }
        self.assertEqual(set(files), expected)
        self.assertEqual(len(V1_BEHAVIOR_MODULES), 12)
        self.assertEqual(fp["tie_mode"], "cabt_index")
        for digest in files.values():
            self.assertEqual(len(digest), 64)

    def test_fingerprint_is_deterministic_and_content_sensitive(self) -> None:
        args = (
            ROOT / "configs/features/v1_state.txt",
            ROOT / "configs/features/v1_action.txt",
        )
        self.assertEqual(
            v1_behavior_fingerprint(*args)["fingerprint"],
            v1_behavior_fingerprint(*args)["fingerprint"],
        )
        # Swapping in a different file changes the fingerprint.
        different = v1_behavior_fingerprint(args[1], args[1])
        self.assertNotEqual(different["fingerprint"], v1_behavior_fingerprint(*args)["fingerprint"])


class DeployManifestTest(unittest.TestCase):
    def test_committed_teacher_lucario_manifest_loads_and_validates(self) -> None:
        manifest, artifact_path = load_deploy_manifest(ROOT / "models/teacher_lucario.deploy.json")
        self.assertTrue(artifact_path.exists())
        self.assertEqual(file_sha256(artifact_path), manifest.model_artifact_sha256)
        # Honest state at generation time: nothing routing-eligible.
        self.assertEqual(manifest.eligible_contexts, frozenset())
        self.assertIn("choose_prize", manifest.intentional_fallback)
        self.assertIn("other", manifest.intentional_fallback)
        fingerprint = manifest.fallback_policy["v1_behavior_fingerprint"]
        self.assertEqual(fingerprint["tie_mode"], "cabt_index")
        self.assertEqual(len(fingerprint["files"]), 14)
        note = manifest.eligibility["note"]
        self.assertIn("not evidence of strength", note)

    def _tmp_manifest(self, mutate) -> Path:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        source = json.loads((ROOT / "models/teacher_lucario.deploy.json").read_text())
        shutil.copy(ROOT / "models/teacher_lucario.policy.json", directory / "teacher_lucario.policy.json")
        mutate(source)
        path = directory / "teacher_lucario.deploy.json"
        path.write_text(json.dumps(source))
        return path

    def test_artifact_hash_mismatch_hard_fails(self) -> None:
        path = self._tmp_manifest(lambda m: m.update(model_artifact_sha256="0" * 64))
        with self.assertRaises(ValueError):
            load_deploy_manifest(path)

    def test_other_never_eligible(self) -> None:
        path = self._tmp_manifest(
            lambda m: (m.update(eligible_contexts=["other"]), m["intentional_fallback"].pop("other"))
        )
        with self.assertRaises(ValueError):
            load_deploy_manifest(path)

    def test_overlap_rejected(self) -> None:
        path = self._tmp_manifest(lambda m: m.update(eligible_contexts=["choose_prize"]))
        with self.assertRaises(ValueError):
            load_deploy_manifest(path)


class LinearHeadSafetyTest(unittest.TestCase):
    def _enc(self, context: str) -> EncodedDecision:
        options = tuple(
            ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={}, select_type=0, context=0, raw_type=7)
            for i in range(2)
        )
        vec = FeatureVector(("f1",), (1.0,))
        return EncodedDecision(
            state=vec, actions=(vec, vec), options=options,
            identity_digests=("a", "b"), context_key=context,
            max_count=1, min_count=0, seat=0, turn=1, joint=(vec, vec),
        )

    def test_missing_head_raises(self) -> None:
        policy = LinearPolicy(contexts={"main": {"f1": 1.0}}, feature_order=("f1",))
        with self.assertRaises(ValueError):
            policy.score(self._enc("discard"))

    def test_empty_head_raises(self) -> None:
        policy = LinearPolicy(contexts={"main": {}}, feature_order=("f1",))
        self.assertFalse(policy.has_head("main"))
        with self.assertRaises(ValueError):
            policy.score(self._enc("main"))

    def test_usable_head_scores(self) -> None:
        policy = LinearPolicy(contexts={"main": {"f1": 2.0}}, feature_order=("f1",))
        self.assertTrue(policy.has_head("main"))
        self.assertEqual(policy.score(self._enc("main")), (2.0, 2.0))


class PropensitySemanticsTest(unittest.TestCase):
    def _enc(self, max_count: int) -> EncodedDecision:
        options = tuple(
            ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={}, select_type=0, context=0, raw_type=7)
            for i in range(4)
        )
        vec = FeatureVector(("f",), (0.0,))
        return EncodedDecision(
            state=vec, actions=(vec,) * 4, options=options,
            identity_digests=("a", "b", "c", "d"), context_key="main",
            max_count=max_count, min_count=0, seat=0, turn=1,
        )

    def test_deterministic(self) -> None:
        selection = ActionSelector("stable").select(self._enc(1), (1.0, 2.0, 3.0, 4.0), 0)
        self.assertEqual(selection.sampler.propensity_semantics, PROPENSITY_DETERMINISTIC)
        self.assertIsNone(selection.probabilities)

    def test_single_draw(self) -> None:
        selection = ActionSelector("stable", temperature=1.0, seed_key="g").select(
            self._enc(1), (1.0, 2.0, 3.0, 4.0), 0
        )
        self.assertEqual(selection.sampler.propensity_semantics, PROPENSITY_SINGLE_DRAW)

    def test_multi_select_is_initial_distribution_only(self) -> None:
        selection = ActionSelector("stable", temperature=1.0, seed_key="g").select(
            self._enc(3), (1.0, 2.0, 3.0, 4.0), 0
        )
        self.assertEqual(
            selection.sampler.propensity_semantics, PROPENSITY_INITIAL_DISTRIBUTION
        )


if __name__ == "__main__":
    unittest.main()
