"""MLP policy runtime + trainer parity tests (mlp_stage_v1)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pokemon_tcg_ai.actions import ActionKind, ActionOption
from pokemon_tcg_ai.features_registry import FeatureVector
from pokemon_tcg_ai.policies import (
    EncodedDecision,
    MLPPolicy,
    PolicyArtifact,
    load_policy,
    load_policy_artifact,
    save_policy_artifact,
)
from pokemon_tcg_ai.policies.encoding import CONTEXT_KEYS

from research.training.scoring import row_scorer
from research.training.train_mlp import forward_scores, option_input, train


STATE = ("s1", "s2")
ACTION = ("action_a", "action_b")
JOINT = ("action_a", "action_b", "joint_x")


def _artifact(rng: np.random.Generator) -> PolicyArtifact:
    dim = len(STATE) + len(ACTION) + len(JOINT) + len(CONTEXT_KEYS)
    w1 = rng.standard_normal((4, dim))
    b1 = rng.standard_normal(4)
    w2 = rng.standard_normal((1, 4))
    return PolicyArtifact(
        policy_type="mlp",
        name="test_mlp",
        version="1.0.0",
        feature_set_id="testset",
        params={
            "layers": [
                {"weights": w1.tolist(), "bias": b1.tolist()},
                {"weights": w2.tolist(), "bias": [0.0]},
            ],
            "state_order": list(STATE),
            "action_order": list(ACTION),
            "joint_order": list(JOINT),
            "context_keys": list(CONTEXT_KEYS),
        },
        training={},
    )


def _decision(rng: np.random.Generator, n_options: int = 3) -> EncodedDecision:
    options = tuple(
        ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={"i": i}, select_type=0, context=0, raw_type=7)
        for i in range(n_options)
    )
    return EncodedDecision(
        state=FeatureVector(STATE, tuple(rng.standard_normal(len(STATE)))),
        actions=tuple(
            FeatureVector(ACTION, tuple(rng.standard_normal(len(ACTION))))
            for _ in range(n_options)
        ),
        options=options,
        identity_digests=tuple(f"d{i}" for i in range(n_options)),
        context_key="main",
        max_count=1,
        min_count=0,
        seat=0,
        turn=3,
        joint=tuple(
            FeatureVector(JOINT, tuple(rng.standard_normal(len(JOINT))))
            for _ in range(n_options)
        ),
    )


def _row_from_decision(enc: EncodedDecision) -> dict:
    return {
        "context_key": enc.context_key,
        "features": {
            "state": list(enc.state.values),
            "actions": [list(v.values) for v in enc.actions],
            "joint": [list(v.values) for v in enc.joint],
        },
    }


class MLPPolicyParityTest(unittest.TestCase):
    def test_pure_python_matches_numpy_mirror(self) -> None:
        rng = np.random.default_rng(3)
        artifact = _artifact(rng)
        policy = load_policy_artifact_as_policy(artifact)
        scorer = row_scorer(artifact)
        for _ in range(5):
            enc = _decision(rng)
            pure = policy.score(enc)
            mirror = scorer(_row_from_decision(enc))
            for a, b in zip(pure, mirror):
                self.assertAlmostEqual(a, float(b), places=4)

    def test_trainer_forward_matches_pure_python(self) -> None:
        rng = np.random.default_rng(7)
        artifact = _artifact(rng)
        policy = load_policy_artifact_as_policy(artifact)
        params = {
            "w1": np.asarray(artifact.params["layers"][0]["weights"], dtype=np.float32),
            "b1": np.asarray(artifact.params["layers"][0]["bias"], dtype=np.float32),
            "w2": np.asarray(artifact.params["layers"][1]["weights"], dtype=np.float32),
        }
        enc = _decision(rng)
        row = _row_from_decision(enc)
        context_index = {key: i for i, key in enumerate(CONTEXT_KEYS)}
        x = np.stack([option_input(row, pos, context_index) for pos in range(3)])
        trainer_scores = forward_scores(params, x)
        for a, b in zip(policy.score(enc), trainer_scores):
            self.assertAlmostEqual(a, float(b), places=4)

    def test_artifact_roundtrip_and_loader_registration(self) -> None:
        rng = np.random.default_rng(11)
        artifact = _artifact(rng)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.policy.json"
            save_policy_artifact(path, artifact)
            json.loads(path.read_text())  # JSON, never pickle
            policy = load_policy(path)
        self.assertIsInstance(policy, MLPPolicy)
        enc = _decision(rng)
        self.assertEqual(len(policy.score(enc)), 3)

    def test_layout_mismatch_is_a_hard_error(self) -> None:
        rng = np.random.default_rng(13)
        policy = load_policy_artifact_as_policy(_artifact(rng))
        enc = _decision(rng)
        bad = EncodedDecision(
            state=FeatureVector(("wrong",), (0.0,)),
            actions=enc.actions,
            options=enc.options,
            identity_digests=enc.identity_digests,
            context_key="main",
            max_count=1,
            min_count=0,
            seat=0,
            turn=3,
            joint=enc.joint,
        )
        with self.assertRaises(ValueError):
            policy.score(bad)

    def test_unknown_context_routes_to_fallback(self) -> None:
        rng = np.random.default_rng(17)
        dim = len(STATE) + len(ACTION) + len(JOINT) + 1  # single context slot
        policy = MLPPolicy(
            layers=[
                {"weights": rng.standard_normal((4, dim)).tolist(),
                 "bias": [0.0] * 4},
                {"weights": rng.standard_normal((1, 4)).tolist(), "bias": [0.0]},
            ],
            state_order=STATE,
            action_order=ACTION,
            joint_order=JOINT,
            context_keys=["main"],
        )
        self.assertTrue(policy.has_head("main"))
        self.assertFalse(policy.has_head("promote"))
        enc = _decision(rng)
        promote_enc = EncodedDecision(
            state=enc.state, actions=enc.actions, options=enc.options,
            identity_digests=enc.identity_digests, context_key="promote",
            max_count=1, min_count=0, seat=0, turn=3, joint=enc.joint,
        )
        with self.assertRaisesRegex(ValueError, "fallback"):
            policy.score(promote_enc)


class MLPTrainerTest(unittest.TestCase):
    def test_learns_synthetic_separable_ranking(self) -> None:
        rng = np.random.default_rng(0)
        dim_x = len(STATE) + len(ACTION) + len(JOINT) + len(CONTEXT_KEYS)
        true_w = rng.standard_normal(dim_x)
        positives = rng.standard_normal((600, dim_x)).astype(np.float32)
        negatives = rng.standard_normal((600, dim_x)).astype(np.float32)
        flip = (positives - negatives) @ true_w < 0
        positives[flip], negatives[flip] = negatives[flip].copy(), positives[flip].copy()
        params, stopping = train(
            positives,
            negatives,
            np.ones(600, dtype=np.float32),
            fold_units=[],
            hidden=8,
            max_steps=800,
            batch=128,
            seed=1,
        )
        margin = forward_scores(params, positives) - forward_scores(params, negatives)
        self.assertGreater((margin > 0).mean(), 0.95)
        self.assertEqual(stopping["fold_decisions"], 0)

    def test_early_stop_keeps_best_checkpoint_deterministically(self) -> None:
        rng = np.random.default_rng(5)
        dim_x = len(STATE) + len(ACTION) + len(JOINT) + len(CONTEXT_KEYS)
        positives = rng.standard_normal((200, dim_x)).astype(np.float32)
        negatives = rng.standard_normal((200, dim_x)).astype(np.float32)
        units = [
            {"x": rng.standard_normal((3, dim_x)).astype(np.float32), "top_set": {0}}
            for _ in range(30)
        ]
        kwargs = dict(hidden=4, max_steps=400, eval_interval=100, batch=64, seed=9)
        a = train(positives, negatives, np.ones(200, dtype=np.float32), units, **kwargs)
        b = train(positives, negatives, np.ones(200, dtype=np.float32), units, **kwargs)
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[1]["chosen_step"] % 100, 0)
        self.assertEqual(a[1]["fold_decisions"], 30)


def load_policy_artifact_as_policy(artifact: PolicyArtifact) -> MLPPolicy:
    from pokemon_tcg_ai.policies.mlp import load_mlp_policy

    return load_mlp_policy(artifact)


if __name__ == "__main__":
    unittest.main()
