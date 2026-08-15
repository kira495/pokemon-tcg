"""Execute one generic A-vs-B CABT match with auditable completion checks.

The completion-issue taxonomy and terminal reward contract are kept
byte-identical to the reviewed paired-battle harness so health tables stay
comparable across both report families.  Result field names are chosen so a
later adapter to ``learning.metrics.EvaluationGame`` is a rename
(``pair_id`` -> scenario, ``outcome_a`` -> GameOutcome, telemetry counts ->
decision/fallback/illegal counts) rather than a computation.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from pokemon_tcg_ai.cabt_protocol import FinishReason
from pokemon_tcg_ai.events import ResultEvent, parse_events
from pokemon_tcg_ai.models import CardDefinition
from pokemon_tcg_ai.policies import Policy, RUNNABLE_POLICIES

from .harness import (
    PolicyTelemetry,
    TrackedPolicyAgent,
    make_cabt_env,
    terminal_rewards_are_valid,
)
from .schedule import MatchJob

ARENA_RESULT_VERSION = "arena-match-result.v1"


class GameObserver(Protocol):
    """Per-decision and per-game hook; the trace/RL capture seam."""

    def on_decision(
        self,
        *,
        seat: int,
        policy_key: str,
        parsed: Any,
        decision: Any,
        elapsed_seconds: float,
    ) -> None: ...

    def on_complete(self, result: Mapping[str, Any]) -> None: ...


class _ObservedPolicy:
    """Forwarding proxy that reports each decision to a game observer.

    Only constructed when an observer is supplied, so the default path adds
    zero overhead and zero behavior risk.  Attribute access is delegated so
    telemetry introspection (``last_pipeline_result`` etc.) still works.
    """

    def __init__(
        self,
        inner: Policy,
        *,
        seat: int,
        policy_key: str,
        observer: GameObserver,
    ) -> None:
        self._inner = inner
        self._seat = seat
        self._policy_key = policy_key
        self._observer = observer

    def decide(self, parsed: Any) -> Any:
        started = time.perf_counter()
        decision = self._inner.decide(parsed)
        elapsed = time.perf_counter() - started
        # Observation must never change the action: observer failures
        # propagate as telemetry errors via TrackedPolicyAgent, not here.
        self._observer.on_decision(
            seat=self._seat,
            policy_key=self._policy_key,
            parsed=parsed,
            decision=decision,
            elapsed_seconds=elapsed,
        )
        return decision

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def make_policy(
    policy_key: str,
    *,
    deck: tuple[int, ...],
    cards: Mapping[int, CardDefinition],
    seed: int,
    seat: int,
) -> Policy:
    policy_type = RUNNABLE_POLICIES.get(policy_key)
    if policy_type is None:
        raise ValueError(f"unknown policy {policy_key!r}")
    return policy_type(deck=deck, cards=cards, seed=seed, seat=seat)


def _terminal_metadata(
    final_agents: tuple[Any, ...],
) -> tuple[str | None, int | None]:
    """Extract CABT's observed finish reason and final turn when exposed."""

    terminal_reason: str | None = None
    final_turn: int | None = None
    for agent in final_agents:
        observation = getattr(agent, "observation", None)
        if observation is None and isinstance(agent, Mapping):
            observation = agent.get("observation")
        if not isinstance(observation, Mapping):
            continue
        current = observation.get("current")
        if isinstance(current, Mapping):
            raw_turn = current.get("turn")
            if isinstance(raw_turn, int) and not isinstance(raw_turn, bool):
                final_turn = max(final_turn or raw_turn, raw_turn)
        if terminal_reason is not None:
            continue
        for event in reversed(parse_events(observation.get("logs"))):
            if not isinstance(event, ResultEvent):
                continue
            reason = event.reason
            terminal_reason = (
                reason.name.lower()
                if isinstance(reason, FinishReason)
                else f"unknown:{reason}"
                if reason is not None
                else None
            )
            break
    return terminal_reason, final_turn


def play_game(
    job: MatchJob,
    *,
    cards: Mapping[int, CardDefinition],
    definition_index: Any,
    decks: Mapping[str, tuple[int, ...]],
    env_factory: Callable[..., Any] | None = None,
    observer: GameObserver | None = None,
    manifest_fingerprint: str = "",
    collect_full_heuristic_traces: bool = False,
) -> dict[str, Any]:
    """Play one scheduled match and return its auditable result record."""

    if env_factory is None:
        env_factory = make_cabt_env
    deck_a = decks[job.deck_a_path]
    deck_b = decks[job.deck_b_path]
    seats: list[tuple[str, str, tuple[int, ...]]] = [("", "", ()), ("", "", ())]
    seats[job.policy_a_seat] = ("a", job.policy_a_key, deck_a)
    seats[job.policy_b_seat] = ("b", job.policy_b_key, deck_b)

    agents: list[TrackedPolicyAgent] = []
    telemetry_by_role: dict[str, PolicyTelemetry] = {}
    for seat, (role, policy_key, deck) in enumerate(seats):
        telemetry = PolicyTelemetry(policy_key=policy_key, role=role)
        policy = make_policy(
            policy_key,
            deck=deck,
            cards=cards,
            seed=job.policy_seed,
            seat=seat,
        )
        if observer is not None:
            policy = _ObservedPolicy(
                policy,
                seat=seat,
                policy_key=policy_key,
                observer=observer,
            )
        telemetry_by_role[role] = telemetry
        agents.append(
            TrackedPolicyAgent(
                policy=policy,
                deck=deck,
                definition_index=definition_index,
                telemetry=telemetry,
            )
        )

    env = env_factory(
        "cabt",
        configuration={"episodeSteps": job.episode_step_limit},
        debug=False,
    )
    started = time.perf_counter()
    environment_exception: dict[str, str] | None = None
    try:
        raw_steps = env.run(agents)
    except Exception as exc:
        raw_steps = getattr(env, "steps", ())
        environment_exception = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
    try:
        steps = tuple(raw_steps or ())
    except (TypeError, ValueError) as exc:
        steps = ()
        if environment_exception is None:
            environment_exception = {
                "type": type(exc).__name__,
                "message": f"invalid environment steps: {exc}",
            }
    elapsed = time.perf_counter() - started

    final = steps[-1] if steps else ()
    try:
        final_agents = tuple(final)
    except TypeError:
        final_agents = ()
    terminal_reason, final_turn = _terminal_metadata(final_agents)
    statuses = [
        str(getattr(agent, "status", "MISSING")) for agent in final_agents
    ]
    rewards = [getattr(agent, "reward", None) for agent in final_agents]
    callback_error_count = sum(
        len(item.callback_errors) for item in telemetry_by_role.values()
    )
    invalid_selection_count = sum(
        item.invalid_selections for item in telemetry_by_role.values()
    )
    rewards_are_valid = terminal_rewards_are_valid(rewards)
    # Kaggle normalizes an episode-step truncation to DONE/DONE with zero
    # rewards.  That is a harness cutoff, not a legally completed CABT game.
    episode_limit_reached = len(steps) >= job.episode_step_limit
    completion_issues: list[str] = []
    if len(final_agents) != 2:
        completion_issues.append("invalid_final_agent_count")
    if statuses != ["DONE", "DONE"]:
        completion_issues.append("non_done_status")
    if environment_exception is not None:
        completion_issues.append("environment_exception")
    if callback_error_count:
        completion_issues.append("policy_callback_error")
    if invalid_selection_count:
        completion_issues.append("invalid_policy_selection")
    if episode_limit_reached:
        completion_issues.append("episode_step_limit_reached")
    if not rewards_are_valid:
        completion_issues.append("invalid_final_rewards")
    legal_completion = not completion_issues

    outcome_a: str | None = None
    if rewards_are_valid:
        reward_a = float(rewards[job.policy_a_seat])
        outcome_a = (
            "win" if reward_a > 0 else "loss" if reward_a < 0 else "draw"
        )

    result = {
        "result_version": ARENA_RESULT_VERSION,
        "manifest_fingerprint": manifest_fingerprint,
        "job_id": job.job_id,
        "job": job.to_data(),
        "statuses": statuses,
        "rewards": rewards,
        "rewards_are_valid": rewards_are_valid,
        "outcome_a": outcome_a,
        "terminal_reason": terminal_reason,
        "terminal_reason_available": terminal_reason is not None,
        "final_turn": final_turn,
        "step_count": len(steps),
        "episode_step_limit": job.episode_step_limit,
        "episode_limit_reached": episode_limit_reached,
        "elapsed_seconds": elapsed,
        "legal_completion": legal_completion,
        "completion_issues": completion_issues,
        "environment_exception": environment_exception,
        "telemetry_a": telemetry_by_role["a"].to_payload(),
        "telemetry_b": telemetry_by_role["b"].to_payload(),
    }
    if collect_full_heuristic_traces:
        result["_heuristic_trace_records_by_role"] = {
            role: tuple(telemetry.heuristic_trace_records)
            for role, telemetry in telemetry_by_role.items()
        }
    if observer is not None:
        observer.on_complete(result)
    return result


__all__ = [
    "ARENA_RESULT_VERSION",
    "GameObserver",
    "make_policy",
    "play_game",
]
