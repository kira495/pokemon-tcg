"""Shared builders for arena tests."""

from __future__ import annotations

from typing import Any

from pokemon_tcg_ai.arena.game import ARENA_RESULT_VERSION
from pokemon_tcg_ai.arena.schedule import (
    ArenaManifest,
    ArenaPolicy,
    MatchJob,
    build_round_robin_manifest,
)

DECK_A = tuple(range(1, 61))
DECK_B = tuple(range(101, 161))
DECK_C = tuple(range(201, 261))


def arena_policy(key: str, deck: tuple[int, ...] = DECK_A) -> ArenaPolicy:
    return ArenaPolicy(
        policy_key=key,
        deck_path=f"decks/{key}.csv",
        deck_card_ids=deck,
    )


def small_manifest(
    *,
    keys: tuple[str, ...] = ("first", "random"),
    decks: tuple[tuple[int, ...], ...] = (DECK_A, DECK_B),
    games_per_pairing: int = 2,
    include_mirrors: bool = False,
    deck_plan: str = "default",
    base_seed: int = 5,
) -> ArenaManifest:
    policies = [
        arena_policy(key, deck) for key, deck in zip(keys, decks)
    ]
    return build_round_robin_manifest(
        policies=policies,
        games_per_pairing=games_per_pairing,
        include_mirrors=include_mirrors,
        deck_plan=deck_plan,
        base_seed=base_seed,
        tournament_id="test",
    )


def telemetry_payload(
    *,
    decisions: int = 10,
    fallback_count: int = 0,
    invalid_selections: int = 0,
    attack_selections: int = 2,
    mean_seconds: float = 0.001,
) -> dict[str, Any]:
    total = decisions * mean_seconds
    return {
        "decisions": decisions,
        "invalid_selections": invalid_selections,
        "callback_errors": [],
        "fallback_count": fallback_count,
        "fallback_diagnostics": {"reason_counts": {}},
        "attack_selection_count": attack_selections,
        "decision_latency": {
            "count": decisions,
            "total_seconds": total,
            "mean_seconds": mean_seconds,
            "p50_seconds": mean_seconds,
            "p95_seconds": mean_seconds,
            "max_seconds": mean_seconds,
        },
    }


def result_row(
    job: MatchJob,
    manifest: ArenaManifest,
    *,
    outcome_a: str | None = "win",
    steps: int = 100,
    attempt_index: int = 0,
    terminal: bool = True,
    legal: bool = True,
    issues: tuple[str, ...] = (),
    worker_id: Any = 1234,
) -> dict[str, Any]:
    if outcome_a == "win":
        reward_a = 1
    elif outcome_a == "loss":
        reward_a = -1
    else:
        reward_a = 0
    rewards = [0, 0]
    rewards[job.policy_a_seat] = reward_a
    rewards[job.policy_b_seat] = -reward_a
    played = outcome_a is not None
    return {
        "result_version": ARENA_RESULT_VERSION,
        "manifest_fingerprint": manifest.fingerprint,
        "job_id": job.job_id,
        "job": job.to_data(),
        "attempt_index": attempt_index,
        "worker_id": worker_id,
        "terminal_attempt": terminal,
        "statuses": ["DONE", "DONE"] if played else [],
        "rewards": rewards if played else [],
        "rewards_are_valid": played,
        "outcome_a": outcome_a,
        "step_count": steps if played else 0,
        "episode_step_limit": job.episode_step_limit,
        "episode_limit_reached": False,
        "elapsed_seconds": 0.5 if played else None,
        "legal_completion": legal,
        "completion_issues": list(issues),
        "environment_exception": None,
        "telemetry_a": telemetry_payload() if played else None,
        "telemetry_b": telemetry_payload() if played else None,
    }
