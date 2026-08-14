"""Schedule determinism, structure, and strict resume validation."""

from __future__ import annotations

import pytest

from pokemon_tcg_ai.arena.schedule import (
    ArenaManifest,
    ArenaPolicy,
    ArenaValidationError,
    build_round_robin_manifest,
    deck_fingerprint,
    pending_jobs,
)
from tests.arena.support import (
    DECK_A,
    DECK_B,
    DECK_C,
    arena_policy,
    result_row,
    small_manifest,
)


def test_manifest_is_deterministic() -> None:
    first = small_manifest()
    second = small_manifest()
    assert first.fingerprint == second.fingerprint
    assert [job.job_id for job in first.jobs] == [
        job.job_id for job in second.jobs
    ]


def test_seed_and_participants_change_fingerprint() -> None:
    base = small_manifest()
    assert base.fingerprint != small_manifest(base_seed=6).fingerprint
    assert (
        base.fingerprint
        != small_manifest(keys=("first", "generic")).fingerprint
    )


def test_policy_seed_derivation_is_pinned() -> None:
    # Golden value: alarms if the canonical seed derivation ever changes,
    # which would silently re-seed every recorded tournament.
    manifest = small_manifest()
    assert manifest.jobs[0].policy_seed == int(
        "2d988ac23f55c019", 16
    ), "policy seed derivation changed; recorded manifests no longer replay"


def test_round_robin_covers_both_seats_with_shared_seed() -> None:
    manifest = small_manifest(games_per_pairing=4)
    by_pair: dict[str, list] = {}
    for job in manifest.jobs:
        by_pair.setdefault(job.pair_id, []).append(job)
    assert len(by_pair) == 2  # 4 games -> 2 seat-swapped pairs
    for jobs in by_pair.values():
        assert sorted(job.policy_a_seat for job in jobs) == [0, 1]
        assert len({job.policy_seed for job in jobs}) == 1
        assert len({job.job_id for job in jobs}) == 2


def test_mirrors_included_and_swap_deduplicated() -> None:
    policies = [
        arena_policy("first", DECK_A),
        arena_policy("random", DECK_B),
    ]
    manifest = build_round_robin_manifest(
        policies=policies,
        games_per_pairing=2,
        include_mirrors=True,
        deck_plan="default_plus_swap",
        base_seed=1,
        tournament_id="test",
    )
    conditions = {
        (job.policy_a_key, job.policy_b_key, job.condition)
        for job in manifest.jobs
    }
    # Mirrors keep only the default condition (same deck both sides);
    # the cross pairing gains the swapped condition.
    assert conditions == {
        ("first", "first", "default_decks"),
        ("random", "random", "default_decks"),
        ("first", "random", "default_decks"),
        ("first", "random", "swapped_decks"),
    }
    swapped = next(
        job for job in manifest.jobs if job.condition == "swapped_decks"
    )
    assert swapped.deck_a_fingerprint == deck_fingerprint(DECK_B)
    assert swapped.deck_b_fingerprint == deck_fingerprint(DECK_A)


def test_games_per_pairing_must_be_even_and_positive() -> None:
    for bad in (0, 1, 3, -2, True):
        with pytest.raises(ArenaValidationError):
            small_manifest(games_per_pairing=bad)


def test_single_policy_requires_mirrors() -> None:
    with pytest.raises(ArenaValidationError):
        build_round_robin_manifest(
            policies=[arena_policy("first")],
            games_per_pairing=2,
            include_mirrors=False,
            base_seed=1,
            tournament_id="test",
        )
    manifest = build_round_robin_manifest(
        policies=[arena_policy("first")],
        games_per_pairing=2,
        include_mirrors=True,
        base_seed=1,
        tournament_id="test",
    )
    assert len(manifest.jobs) == 2


def test_deck_must_have_sixty_cards() -> None:
    with pytest.raises(ArenaValidationError):
        ArenaPolicy(
            policy_key="first",
            deck_path="x.csv",
            deck_card_ids=tuple(range(59)),
        )


def test_manifest_round_trips_through_data() -> None:
    manifest = small_manifest(
        keys=("first", "random", "generic"),
        decks=(DECK_A, DECK_B, DECK_C),
        deck_plan="default_plus_swap",
        include_mirrors=True,
    )
    restored = ArenaManifest.from_data(manifest.to_data())
    assert restored.fingerprint == manifest.fingerprint


def test_pending_jobs_filters_terminal_attempts() -> None:
    manifest = small_manifest()
    done = result_row(manifest.jobs[0], manifest)
    failed_retryable = result_row(
        manifest.jobs[1],
        manifest,
        outcome_a=None,
        terminal=False,
        legal=False,
        issues=("worker_timeout",),
        worker_id=None,
    )
    remaining = pending_jobs(manifest, [done, failed_retryable])
    assert manifest.jobs[0].job_id not in {
        job.job_id for job in remaining
    }
    assert manifest.jobs[1].job_id in {job.job_id for job in remaining}


def test_pending_jobs_rejects_foreign_unknown_and_duplicate_rows() -> None:
    manifest = small_manifest()
    other = small_manifest(base_seed=99)
    row = result_row(manifest.jobs[0], manifest)

    foreign = dict(row, manifest_fingerprint=other.fingerprint)
    with pytest.raises(ArenaValidationError):
        pending_jobs(manifest, [foreign])

    unknown = dict(row, job_id=other.jobs[0].job_id)
    with pytest.raises(ArenaValidationError):
        pending_jobs(manifest, [unknown])

    with pytest.raises(ArenaValidationError):
        pending_jobs(manifest, [row, dict(row)])
