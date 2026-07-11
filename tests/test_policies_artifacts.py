"""Policy artifact envelope tests (ADR-0007: JSON only, hard-fail on mismatch)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.policies import (
    LexicographicScoringPolicy,
    PolicyArtifact,
    load_policy,
    load_policy_artifact,
    save_policy_artifact,
)


class ArtifactTest(unittest.TestCase):
    def _tmp(self) -> Path:
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        return Path(directory)

    def test_roundtrip(self) -> None:
        path = self._tmp() / "policy.json"
        artifact = PolicyArtifact(
            policy_type="lexicographic_v1",
            name="v1",
            version="1.0.0",
            feature_set_id="v1files-abc",
            params={"contexts": {}},
            training={"dataset_id": None},
        )
        save_policy_artifact(path, artifact)
        loaded = load_policy_artifact(path)
        self.assertEqual(loaded, artifact)

    def test_load_policy_dispatches_lexicographic(self) -> None:
        path = self._tmp() / "policy.json"
        save_policy_artifact(
            path,
            PolicyArtifact(policy_type="lexicographic_v1", name="v1", version="1.0.0"),
        )
        policy = load_policy(path)
        self.assertIsInstance(policy, LexicographicScoringPolicy)

    def test_unknown_policy_type_fails(self) -> None:
        path = self._tmp() / "policy.json"
        save_policy_artifact(
            path,
            PolicyArtifact(policy_type="does_not_exist", name="x", version="0"),
        )
        with self.assertRaises(ValueError):
            load_policy(path)

    def test_missing_fields_fail(self) -> None:
        path = self._tmp() / "policy.json"
        path.write_text(json.dumps({"policy_type": "linear"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_policy_artifact(path)

    def test_wrong_schema_version_fails(self) -> None:
        path = self._tmp() / "policy.json"
        payload = PolicyArtifact(
            policy_type="lexicographic_v1", name="v1", version="1.0.0"
        ).to_dict()
        payload["schema_version"] = 99
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_policy_artifact(path)


if __name__ == "__main__":
    unittest.main()
