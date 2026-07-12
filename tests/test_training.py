"""Iteration-5 training tests: D.1 pair construction, trainer convergence on
synthetic separable data, LinearPolicy == training-time scorer, IUT gate, and
tactical-analyzer predicates."""

from __future__ import annotations

import unittest

import numpy as np

from pokemon_tcg_ai.features_registry import FeatureVector
from pokemon_tcg_ai.policies import (
    ActionSelection,
    EncodedDecision,
    LinearPolicy,
    PolicyArtifact,
    load_policy,
    save_policy_artifact,
)
from pokemon_tcg_ai.actions import ActionKind, ActionOption

from research.analysis.promotion import iut_promotion_gate
from research.analysis.stats import Stratum
from research.analysis.tactical import FeatureIndex, analyze_decision
from research.training.pairs import PairingConfig, pairs_for_decision
from research.training.train_linear import build_artifact, train_weights


def _row(
    digests: list[str],
    chosen: list[int],
    scores: list[float] | None = None,
    context: str = "main",
    max_negatives_test_options: int | None = None,
) -> dict:
    options = [
        {"index": i, "kind": "play_card", "identity_digest": d, "raw": {}}
        for i, d in enumerate(digests)
    ]
    return {
        "decision_id": "run:battle_0001:0:0",
        "context_key": context,
        "options": options,
        "behavior": {"chosen_indices": chosen, "scores": scores},
        "features": {"joint": [[0.0]] * len(digests)},
        "outcome": {"result": "clean_win", "usable_for_outcome_labels": True},
        "game_id": "run:battle_0001",
    }


class PairConstructionTest(unittest.TestCase):
    def test_weights_sum_to_one_per_decision(self) -> None:
        row = _row(["a", "b", "c", "d"], chosen=[0])
        pairs = pairs_for_decision(row)
        self.assertEqual(len(pairs), 3)
        self.assertAlmostEqual(sum(p.weight for p in pairs), 1.0)

    def test_tie_set_pairing_excludes_intra_tie_pairs(self) -> None:
        # Behavior scores: options 0 and 1 tie at the top.
        row = _row(["a", "b", "c", "d"], chosen=[0], scores=[5.0, 5.0, 1.0, 0.0])
        pairs = pairs_for_decision(row)
        positives = {p.positive_position for p in pairs}
        negatives = {p.negative_position for p in pairs}
        self.assertEqual(positives, {0, 1})
        self.assertEqual(negatives, {2, 3})
        # 1/(|T| x |R|) = 1/4 each, summing to 1.
        self.assertTrue(all(abs(p.weight - 0.25) < 1e-9 for p in pairs))
        self.assertAlmostEqual(sum(p.weight for p in pairs), 1.0)

    def test_duplicate_options_collapse_and_never_pair(self) -> None:
        # Two identical copies (same digest) — chosen one must not be trained
        # above its duplicate.
        row = _row(["a", "a", "b"], chosen=[0])
        pairs = pairs_for_decision(row)
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair.positive_position, 0)  # class representative
        self.assertEqual(pair.negative_position, 2)
        self.assertAlmostEqual(pair.weight, 1.0)

    def test_forced_decisions_excluded(self) -> None:
        self.assertEqual(pairs_for_decision(_row(["a"], chosen=[0])), [])
        # All options identical: one equivalence class, no ranking signal.
        self.assertEqual(pairs_for_decision(_row(["a", "a"], chosen=[0])), [])

    def test_all_options_tied_yields_no_pairs(self) -> None:
        row = _row(["a", "b"], chosen=[0], scores=[1.0, 1.0])
        self.assertEqual(pairs_for_decision(row), [])

    def test_multi_select_weights(self) -> None:
        row = _row(["a", "b", "c", "d"], chosen=[0, 1])
        pairs = pairs_for_decision(row)
        self.assertEqual(len(pairs), 4)  # |S|=2 x |R|=2
        self.assertTrue(all(abs(p.weight - 0.25) < 1e-9 for p in pairs))

    def test_negative_sampling_is_deterministic_and_includes_hardest(self) -> None:
        digests = [f"d{i}" for i in range(14)]
        # Position 0 wins (10.0); the highest-scored rejected option is 13 (6.0).
        scores = [10.0] + [float(i) / 2 for i in range(13)]
        row = _row(digests, chosen=[0], scores=scores)
        config = PairingConfig(max_negatives=4)
        first = pairs_for_decision(row, config)
        second = pairs_for_decision(row, config)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertIn(13, {p.negative_position for p in first})  # hardest negative kept
        self.assertAlmostEqual(sum(p.weight for p in first), 1.0)

    def test_context_multiplier(self) -> None:
        row = _row(["a", "b"], chosen=[0], context="discard")
        config = PairingConfig(context_multipliers={"discard": 0.5})
        pairs = pairs_for_decision(row, config)
        self.assertAlmostEqual(sum(p.weight for p in pairs), 0.5)


class TrainerTest(unittest.TestCase):
    def test_recovers_synthetic_separable_ranking(self) -> None:
        rng = np.random.default_rng(0)
        true_w = np.array([2.0, -1.0, 0.5], dtype=np.float32)
        diffs = rng.normal(size=(400, 3)).astype(np.float32)
        # Orient every pair so the true model prefers positive over negative.
        flip = (diffs @ true_w) < 0
        diffs[flip] *= -1
        weights = train_weights(
            {"main": diffs}, {"main": np.ones(400, dtype=np.float32)},
            l2=1e-5, epochs=400,
        )
        learned = weights["main"]
        agreement = ((diffs @ learned) > 0).mean()
        self.assertGreater(agreement, 0.98)

    def test_early_stopping_keeps_best_fold_checkpoint(self) -> None:
        from research.training.train_linear import train_weights_early_stop

        rng = np.random.default_rng(0)
        true_w = np.array([2.0, -1.0, 0.5], dtype=np.float32)
        diffs = rng.normal(size=(400, 3)).astype(np.float32)
        flip = (diffs @ true_w) < 0
        diffs[flip] *= -1
        # Fold decisions the true model gets right: option 0 preferred.
        joints = [
            np.stack([vector, np.zeros(3, dtype=np.float32)])
            for vector in rng.normal(size=(40, 3)).astype(np.float32) @ np.diag([1, 1, 1])
        ]
        top_sets = [({0} if (joint[0] @ true_w) > 0 else {1}) for joint in joints]

        weights, stopping = train_weights_early_stop(
            {"main": diffs},
            {"main": np.ones(400, dtype=np.float32)},
            {"main": (joints, top_sets)},
            l2=1e-5,
            max_epochs=600,
            interval=100,
        )
        meta = stopping["main"]
        self.assertGreater(meta["fold_agreement"], 0.9)
        self.assertEqual(meta["fold_decisions"], 40)
        self.assertLessEqual(meta["chosen_epoch"], 600)
        self.assertEqual(meta["chosen_epoch"] % 100, 0)
        # Returned weights are the checkpoint, not the final iterate: they
        # must reproduce the recorded fold agreement exactly.
        from research.training.train_linear import _fold_agreement

        self.assertAlmostEqual(
            _fold_agreement(weights["main"], joints, top_sets),
            meta["fold_agreement"],
            places=6,
        )

    def test_early_stopping_without_fold_falls_back_to_max_epochs(self) -> None:
        from research.training.train_linear import train_weights_early_stop

        diffs = np.ones((10, 3), dtype=np.float32)
        weights, stopping = train_weights_early_stop(
            {"main": diffs},
            {"main": np.ones(10, dtype=np.float32)},
            {},
            max_epochs=100,
            interval=50,
        )
        self.assertEqual(stopping["main"]["chosen_epoch"], 100)
        self.assertIsNone(stopping["main"]["fold_agreement"])
        self.assertEqual(weights["main"].shape, (3,))

    def test_linear_policy_matches_training_scorer(self) -> None:
        names = ("f1", "f2", "f3")
        w = np.array([0.5, -2.0, 1.25], dtype=np.float32)
        artifact = build_artifact(
            "test", {"main": w}, names, "fs-test", {"dataset": "synthetic"}
        )
        policy = LinearPolicy(
            contexts=artifact.params["contexts"],
            feature_order=artifact.params["feature_order"],
        )
        phi = [(0.0, 1.0, 2.0), (3.0, 0.5, -1.0)]
        joint = tuple(FeatureVector(names, values) for values in phi)
        options = tuple(
            ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={}, select_type=0, context=0, raw_type=7)
            for i in range(2)
        )
        vec = FeatureVector(("s",), (0.0,))
        enc = EncodedDecision(
            state=vec, actions=(vec, vec), options=options,
            identity_digests=("x", "y"), context_key="main",
            max_count=1, min_count=0, seat=0, turn=1, joint=joint,
        )
        scores = policy.score(enc)
        expected = [float(np.dot(np.asarray(values, dtype=np.float32), w)) for values in phi]
        for got, want in zip(scores, expected):
            self.assertAlmostEqual(got, want, places=4)

    def test_artifact_roundtrip_through_loader(self) -> None:
        import tempfile, shutil
        from pathlib import Path

        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        artifact = build_artifact(
            "roundtrip",
            {"main": np.array([1.0, 0.0, -1.0], dtype=np.float32)},
            ("f1", "f2", "f3"),
            "fs-test",
            {},
        )
        path = directory / "m.policy.json"
        save_policy_artifact(path, artifact)
        policy = load_policy(path)
        self.assertIsInstance(policy, LinearPolicy)
        # Zero weights are pruned from the artifact but order is preserved.
        self.assertEqual(policy.feature_order, ("f1", "f2", "f3"))


class PromotionGateTest(unittest.TestCase):
    def test_promotes_on_clear_improvement(self) -> None:
        strata = [
            Stratum("a", 1.0, 150, 200, 90, 200),
            Stratum("b", 1.0, 140, 200, 100, 200),
        ]
        gate = iut_promotion_gate(strata)
        self.assertEqual(gate["decision"], "promoted")

    def test_rejects_on_stratum_regression(self) -> None:
        strata = [
            Stratum("a", 1.0, 190, 200, 90, 200),   # huge win
            Stratum("b", 1.0, 40, 200, 100, 200),   # big regression
        ]
        gate = iut_promotion_gate(strata)
        self.assertEqual(gate["decision"], "rejected")
        self.assertEqual(gate["reason"], "stratum_noninferiority_failed")

    def test_inconclusive_on_small_samples(self) -> None:
        strata = [Stratum("a", 1.0, 6, 10, 5, 10)]
        gate = iut_promotion_gate(strata)
        self.assertEqual(gate["decision"], "inconclusive")


class TacticalTest(unittest.TestCase):
    def _manifest(self) -> dict:
        return {
            "action": [
                {"name": "action_modeled_wins_by_prizes"},
                {"name": "action_modeled_would_ko_est"},
                {"name": "action_modeled_damage_is_variable"},
                {"name": "action_modeled_target_ready_exact"},
                {"name": "action_modeled_target_uncertain"},
            ]
        }

    def _tactical_row(self, kinds, chosen, feature_rows, context="main") -> dict:
        return {
            "decision_id": "g:0:0",
            "context_key": context,
            "options": [
                {"index": i, "kind": kind, "identity_digest": f"d{i}", "raw": {}}
                for i, kind in enumerate(kinds)
            ],
            "behavior": {"chosen_indices": chosen, "scores": None},
            "features": {"actions": feature_rows},
        }

    def test_missed_win_is_estimated_basis(self) -> None:
        row = self._tactical_row(
            ["attack", "end_turn"],
            chosen=[1],
            feature_rows=[[1, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
        )
        labels = list(analyze_decision(row, FeatureIndex(self._manifest())))
        names = {label.label for label in labels}
        self.assertIn("missed_win_by_prizes", names)
        win_label = next(l for l in labels if l.label == "missed_win_by_prizes")
        self.assertEqual(win_label.basis, "estimated")
        self.assertIn("passed_with_playable_actions", names)
        passed = next(l for l in labels if l.label == "passed_with_playable_actions")
        self.assertEqual(passed.basis, "exact")

    def test_no_labels_when_choice_is_fine(self) -> None:
        row = self._tactical_row(
            ["attack", "end_turn"],
            chosen=[0],
            feature_rows=[[1, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
        )
        self.assertEqual(list(analyze_decision(row, FeatureIndex(self._manifest()))), [])

    def test_promote_predicate_exact_basis(self) -> None:
        row = self._tactical_row(
            ["choose_new_active", "choose_new_active"],
            chosen=[1],
            feature_rows=[[0, 0, 0, 1, 0], [0, 0, 0, 0, 0]],
            context="promote",
        )
        labels = list(analyze_decision(row, FeatureIndex(self._manifest())))
        promote = next(l for l in labels if l.label == "promoted_unready_over_ready")
        self.assertEqual(promote.basis, "exact")


if __name__ == "__main__":
    unittest.main()
