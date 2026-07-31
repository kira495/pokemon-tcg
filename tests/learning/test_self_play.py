from __future__ import annotations

import json
import unittest
from dataclasses import replace

from pokemon_tcg_ai.learning import (
    PopulationRole,
    SelfPlayDeck,
    SelfPlayJobResult,
    SelfPlayManifest,
    SelfPlayPolicy,
    SelfPlayResultStatus,
    SelfPlayValidationError,
    build_self_play_manifest,
    canonical_fingerprint,
    pending_self_play_jobs,
)


def _policies() -> tuple[SelfPlayPolicy, ...]:
    return (
        SelfPlayPolicy(
            policy_id="candidate",
            population_role=PopulationRole.CURRENT,
            implementation_version="policy.v2",
            artifact_fingerprint="artifact-current",
        ),
        SelfPlayPolicy(
            policy_id="previous",
            population_role=PopulationRole.HISTORICAL,
            implementation_version="policy.v1",
            artifact_fingerprint="artifact-previous",
        ),
        SelfPlayPolicy(
            policy_id="heuristic",
            population_role=PopulationRole.HEURISTIC,
            implementation_version="heuristic.v1",
        ),
        SelfPlayPolicy(
            policy_id="shallow",
            population_role=PopulationRole.VARIED_STRENGTH,
            implementation_version="search-shallow.v1",
        ),
    )


def _deck() -> SelfPlayDeck:
    return SelfPlayDeck(
        deck_fingerprint="deck-fingerprint",
        profile_fingerprint="profile-fingerprint",
        source_fingerprint="source-fingerprint",
    )


class SelfPlayManifestTest(unittest.TestCase):
    def test_schedule_is_deterministic_diverse_and_seat_balanced(self) -> None:
        first = build_self_play_manifest(
            policies=_policies(),
            decks=(_deck(),),
            seeds=(5,),
            schedule_seed="schedule",
        )
        second = build_self_play_manifest(
            policies=tuple(reversed(_policies())),
            decks=(_deck(),),
            seeds=(5,),
            schedule_seed="schedule",
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first.jobs), 12)
        self.assertEqual(
            SelfPlayManifest.from_data(json.loads(first.to_json())),
            first,
        )
        pairings: dict[str, set[int]] = {}
        for job in first.jobs:
            pairings.setdefault(job.pairing_id, set()).add(
                job.policy_a_seat
            )
        self.assertTrue(
            all(seats == {0, 1} for seats in pairings.values())
        )

    def test_pending_jobs_validate_manifest_and_do_not_claim_completion(
        self,
    ) -> None:
        manifest = build_self_play_manifest(
            policies=_policies(),
            decks=(_deck(),),
            seeds=(7,),
        )
        completed_job = manifest.jobs[0]
        result = SelfPlayJobResult(
            job_id=completed_job.job_id,
            manifest_fingerprint=manifest.fingerprint,
            status=SelfPlayResultStatus.COMPLETED,
            trace_fingerprint=canonical_fingerprint({"trace": "one"}),
            replay_fingerprint=canonical_fingerprint({"replay": "one"}),
            winner_seat=None,
            decision_counts=(10, 11),
            fallback_counts=(0, 1),
        )

        pending = pending_self_play_jobs(manifest, (result,))

        self.assertEqual(len(pending), len(manifest.jobs) - 1)
        self.assertNotIn(completed_job, pending)
        self.assertEqual(
            SelfPlayJobResult.from_data(result.to_data()), result
        )
        tampered = result.to_data()
        tampered["winner_seat"] = 0
        with self.assertRaisesRegex(
            SelfPlayValidationError, "fingerprint mismatch"
        ):
            SelfPlayJobResult.from_data(tampered)

    def test_population_without_required_policy_roles_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            SelfPlayValidationError, "missing required roles"
        ):
            build_self_play_manifest(
                policies=_policies()[:2],
                decks=(_deck(),),
                seeds=(1,),
            )

    def test_repeats_get_unique_effective_seeds_and_faults_remain_pending(
        self,
    ) -> None:
        manifest = build_self_play_manifest(
            policies=_policies(),
            decks=(_deck(),),
            seeds=(3,),
            repeats=2,
        )
        first_job = manifest.jobs[0]
        same_pair = tuple(
            job
            for job in manifest.jobs
            if (
                job.policy_a_id,
                job.policy_b_id,
                job.policy_a_deck_fingerprint,
                job.policy_b_deck_fingerprint,
                job.policy_a_seat,
            )
            == (
                first_job.policy_a_id,
                first_job.policy_b_id,
                first_job.policy_a_deck_fingerprint,
                first_job.policy_b_deck_fingerprint,
                first_job.policy_a_seat,
            )
        )
        self.assertEqual({job.base_seed for job in same_pair}, {3})
        self.assertEqual(len({job.seed for job in same_pair}), 2)

        fault = SelfPlayJobResult(
            job_id=first_job.job_id,
            manifest_fingerprint=manifest.fingerprint,
            status=SelfPlayResultStatus.FAULT,
            trace_fingerprint=canonical_fingerprint(
                {"fault_trace": first_job.job_id}
            ),
            replay_fingerprint=canonical_fingerprint(
                {"fault_replay": first_job.job_id}
            ),
            winner_seat=None,
            decision_counts=(0, 0),
            fallback_counts=(0, 0),
        )
        self.assertIn(
            first_job, pending_self_play_jobs(manifest, (fault,))
        )
        retry = SelfPlayJobResult(
            job_id=first_job.job_id,
            manifest_fingerprint=manifest.fingerprint,
            status=SelfPlayResultStatus.COMPLETED,
            attempt_index=1,
            trace_fingerprint=canonical_fingerprint(
                {"retry_trace": first_job.job_id}
            ),
            replay_fingerprint=canonical_fingerprint(
                {"retry_replay": first_job.job_id}
            ),
            winner_seat=0,
            decision_counts=(4, 4),
            fallback_counts=(0, 0),
        )
        self.assertNotIn(
            first_job,
            pending_self_play_jobs(manifest, (fault, retry)),
        )

    def test_manifest_loader_binds_job_ids_to_every_job_field(self) -> None:
        manifest = build_self_play_manifest(
            policies=_policies(),
            decks=(_deck(),),
            seeds=(11,),
        )
        first = manifest.jobs[0]
        peer = next(
            job
            for job in manifest.jobs
            if job.pairing_id == first.pairing_id
            and job.policy_a_seat != first.policy_a_seat
        )
        forged_jobs = tuple(
            replace(job, policy_a_seat=1 - job.policy_a_seat)
            if job.job_id in {first.job_id, peer.job_id}
            else job
            for job in manifest.jobs
        )
        with self.assertRaisesRegex(
            SelfPlayValidationError, "declared complete schedule"
        ):
            replace(manifest, jobs=forged_jobs, fingerprint="")

    def test_job_identity_binds_policy_and_deck_runtime_sources(self) -> None:
        first = build_self_play_manifest(
            policies=_policies(),
            decks=(_deck(),),
            seeds=(12,),
        )
        changed_policies = tuple(
            replace(policy, artifact_fingerprint="new-artifact")
            if policy.policy_id == "candidate"
            else policy
            for policy in _policies()
        )
        changed = build_self_play_manifest(
            policies=changed_policies,
            decks=(_deck(),),
            seeds=(12,),
        )
        first_candidate_jobs = tuple(
            job
            for job in first.jobs
            if "candidate" in (job.policy_a_id, job.policy_b_id)
        )
        changed_candidate_jobs = tuple(
            job
            for job in changed.jobs
            if "candidate" in (job.policy_a_id, job.policy_b_id)
        )
        self.assertTrue(
            {job.job_id for job in first_candidate_jobs}.isdisjoint(
                job.job_id for job in changed_candidate_jobs
            )
        )
        self.assertTrue(
            {
                job.trace_output_key for job in first_candidate_jobs
            }.isdisjoint(
                job.trace_output_key for job in changed_candidate_jobs
            )
        )

    def test_result_loader_checks_hard_oracle_counter_shape(self) -> None:
        manifest = build_self_play_manifest(
            policies=_policies(),
            decks=(_deck(),),
            seeds=(13,),
        )
        result = SelfPlayJobResult(
            job_id=manifest.jobs[0].job_id,
            manifest_fingerprint=manifest.fingerprint,
            status=SelfPlayResultStatus.COMPLETED,
            trace_fingerprint=canonical_fingerprint({"trace": "shape"}),
            replay_fingerprint=canonical_fingerprint({"replay": "shape"}),
            winner_seat=None,
            decision_counts=(1, 1),
            fallback_counts=(0, 0),
            hard_oracle_decisions=(1, 1),
        )
        malformed = result.to_data()
        malformed["hard_oracle_decisions"] = "not-a-list"
        with self.assertRaisesRegex(
            SelfPlayValidationError, "counters must be lists"
        ):
            SelfPlayJobResult.from_data(malformed)


if __name__ == "__main__":
    unittest.main()
