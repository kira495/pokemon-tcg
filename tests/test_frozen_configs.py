"""Frozen Step-3 threshold configs (R5 Step 3, ADR-0013).

These artifacts were frozen BEFORE any curve2 retraining or inspection.
The tests pin the exact preregistered values: editing a threshold breaks a
test AND the content hash — both on purpose.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.policies.encoding import CONTEXT_KEYS
from research.records.frozen_config import (
    compute_content_hash,
    load_frozen_config,
    write_frozen_config,
)
from research.records.primary_opponents import load_primary_opponent_set


ROOT = Path(__file__).resolve().parents[1]
ELIGIBILITY_V2 = ROOT / "research" / "configs" / "routing_eligibility" / "v2.json"
EXPOSURE_GATE_V1 = ROOT / "research" / "configs" / "promotion" / "exposure_gate_v1.json"
LINEAR_FALSIFIER_V1 = ROOT / "research" / "configs" / "promotion" / "linear_falsifier_v1.json"


class FrozenConfigHelperTest(unittest.TestCase):
    def test_write_stamps_hash_and_refuses_overwrite(self) -> None:
        tmp = Path(tempfile.mkdtemp()) / "frozen.json"
        digest = write_frozen_config(tmp, {"id": "x", "value": 1})
        loaded = load_frozen_config(tmp)
        self.assertEqual(loaded["content_hash"], digest)
        with self.assertRaises(FileExistsError):
            write_frozen_config(tmp, {"id": "x", "value": 2})

    def test_tampering_hard_fails_on_load(self) -> None:
        tmp = Path(tempfile.mkdtemp()) / "frozen.json"
        write_frozen_config(tmp, {"id": "x", "value": 1})
        payload = json.loads(tmp.read_text(encoding="utf-8"))
        payload["value"] = 2
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_frozen_config(tmp)


class EligibilityV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_frozen_config(ELIGIBILITY_V2)

    def test_references_the_frozen_primary_opponent_set(self) -> None:
        primary = load_primary_opponent_set()
        self.assertEqual(self.config["primary_opponent_set_hash"], primary["content_hash"])
        self.assertEqual(self.config["gate_logic_version"], "iut.v2")

    def test_g2_is_data_sufficiency_only_with_exact_floors(self) -> None:
        g2 = self.config["g2_model_support"]
        self.assertEqual(g2["min_unique_train_decisions"], 300)
        self.assertEqual(g2["min_unique_train_games"], 20)
        self.assertEqual(g2["min_distinct_games_per_primary_stratum"], 5)
        self.assertTrue(g2["require_both_seats"])
        self.assertEqual(g2["min_independent_runs"], 2)
        self.assertEqual(g2["deck_families"], ["mega_lucario_ex"])
        # No quality/agreement thresholds hide inside the data gate.
        self.assertFalse(
            [key for key in g2 if "agreement" in key or "ci_low" in key or "topset" in key]
        )

    def test_g3_bootstrap_is_fully_specified(self) -> None:
        g3 = self.config["g3_imitation_admission"]
        self.assertEqual(g3["method"], "stratified_game_cluster_bootstrap")
        self.assertEqual(g3["min_agreement_ci_low"], 0.70)
        self.assertEqual(g3["interval_percentiles"], [0.025, 0.975])
        self.assertEqual(g3["min_valid_replicates"], 2000)
        self.assertEqual(g3["min_valid_replicate_fraction"], 0.95)
        self.assertEqual(g3["support_failure_reason"], "insufficient_bootstrap_support")
        self.assertEqual(sum(g3["stratum_weights"].values()), 1.0)
        self.assertEqual(
            sorted(g3["stratum_weights"]),
            [
                "mega_abomasnow_ex/seat0",
                "mega_abomasnow_ex/seat1",
                "mega_lucario_ex/seat0",
                "mega_lucario_ex/seat1",
            ],
        )
        self.assertIn("holdout_id", g3["seed_derivation"])
        self.assertIn("candidate_artifact_hash", g3["seed_derivation"])

    def test_never_routed_contexts(self) -> None:
        self.assertEqual(self.config["never_routed"], ["choose_prize", "other"])
        for key in self.config["never_routed"]:
            self.assertIn(key, CONTEXT_KEYS)


class ExposureGateV1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_frozen_config(EXPOSURE_GATE_V1)

    def test_exact_floors(self) -> None:
        self.assertTrue(self.config["exclude_forced_decisions"])
        self.assertEqual(self.config["min_learned_share_of_nonforced_decisions"], 0.20)
        self.assertEqual(self.config["min_learned_share_of_games"], 0.80)
        self.assertEqual(self.config["min_decision_exposure_per_primary_stratum"], 0.10)
        self.assertEqual(self.config["min_strategic_contexts_passing_g2_and_g3"], 1)
        self.assertEqual(self.config["min_strategic_share_of_learned_decisions"], 0.50)

    def test_strategic_and_never_routed_context_sets(self) -> None:
        strategic = self.config["strategic_contexts"]
        self.assertEqual(
            strategic, ["main", "promote", "search_pick", "discard", "energy_discard"]
        )
        never = set(self.config["never_routed"])
        self.assertEqual(never, {"choose_prize", "other"})
        self.assertFalse(never & set(strategic))
        for key in list(strategic) + sorted(never):
            self.assertIn(key, CONTEXT_KEYS)

    def test_references_the_frozen_primary_opponent_set(self) -> None:
        primary = load_primary_opponent_set()
        self.assertEqual(self.config["primary_opponent_set_hash"], primary["content_hash"])


class LinearFalsifierV1Test(unittest.TestCase):
    def test_exact_falsifier_rule(self) -> None:
        config = load_frozen_config(LINEAR_FALSIFIER_V1)
        self.assertEqual(config["context"], "promote")
        self.assertEqual(config["min_improvement_points"], 2.0)
        self.assertEqual(config["max_interaction_rounds"], 2)
        self.assertIn("holdout is never read", config["mining_data_rule"])
        self.assertIn("linear representation exhausted", config["on_fire"])

    def test_all_step3_configs_precede_curve2_work(self) -> None:
        # The freeze artifacts exist and hash-verify; curve2 retraining code
        # paths (Step 5) must load them rather than re-deriving thresholds.
        for path in (ELIGIBILITY_V2, EXPOSURE_GATE_V1, LINEAR_FALSIFIER_V1):
            payload = load_frozen_config(path)
            self.assertEqual(payload["content_hash"], compute_content_hash(payload))


if __name__ == "__main__":
    unittest.main()
