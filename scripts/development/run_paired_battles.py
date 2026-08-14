"""Run a small, two-arm, seat-swapped CABT policy evaluation matrix.

This is an evaluation harness, not a second simulator.  The installed CABT
environment and registered production policies are used unchanged.  Each
baseline/search arm faces the same heuristic opponent under matched deck, seat,
and policy-seed labels.  CABT does not expose a simulator seed through its
Python/native battle ABI, so neither seat nor arm matching is reported as a
common-random-number experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pokemon_tcg_ai.actions import AttackOption
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck, validate_deck
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.grind_manifest import load_heuristic_grind_manifest
from pokemon_tcg_ai.models import CardDefinition
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.policies import Decision, Policy, RUNNABLE_POLICIES
from pokemon_tcg_ai.search.aggregate import ChanceStatus
from pokemon_tcg_ai.search.trace import SearchOutcome


REPORT_VERSION = "paired-battle-evaluation.v2"
APPROVED_CANDIDATE_ARMS = (
    ("baseline", "strategic"),
    ("search", "strategic_search"),
)
APPROVED_REFERENCE_POLICY = "strategic"
DEFAULT_MATCHUPS = (
    (
        "configs/decks/mega_lucario_ex.csv",
        "configs/decks/dragapult_ex.csv",
    ),
    (
        "configs/decks/dragapult_ex.csv",
        "configs/decks/iono.csv",
    ),
    (
        "configs/decks/mega_abomasnow_ex.csv",
        "configs/decks/mega_lucario_ex.csv",
    ),
)
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _repo_input_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else _REPO_ROOT / path


def _enum_value(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw)


def _safe_rate(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


def _latency_summary(values: Sequence[float]) -> dict[str, Any]:
    materialized = tuple(float(value) for value in values)
    if not materialized:
        return {
            "count": 0,
            "total_seconds": 0.0,
            "mean_seconds": None,
            "p50_seconds": None,
            "p95_seconds": None,
            "max_seconds": None,
        }
    return {
        "count": len(materialized),
        "total_seconds": sum(materialized),
        "mean_seconds": statistics.fmean(materialized),
        "p50_seconds": _percentile(materialized, 0.50),
        "p95_seconds": _percentile(materialized, 0.95),
        "max_seconds": max(materialized),
    }


def _terminal_rewards_are_valid(rewards: Sequence[Any]) -> bool:
    """Accept only CABT's documented two-player terminal reward vectors."""

    if len(rewards) != 2 or any(
        isinstance(reward, bool)
        or not isinstance(reward, (int, float))
        or not math.isfinite(float(reward))
        for reward in rewards
    ):
        return False
    return tuple(float(reward) for reward in rewards) in {
        (1.0, -1.0),
        (-1.0, 1.0),
        (0.0, 0.0),
    }


def _deck_fingerprint(deck: Sequence[int]) -> str:
    payload = ",".join(str(card_id) for card_id in deck).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, kw_only=True)
class MatchSpec:
    candidate_arm: str
    candidate_policy_key: str
    matchup_index: int
    pair_index: int
    leg: int
    policy_seed: int
    candidate_seat: int
    candidate_deck_path: str
    reference_deck_path: str

    @property
    def match_id(self) -> str:
        return (
            f"arm:{self.candidate_arm}:matchup:{self.matchup_index}:"
            f"pair:{self.pair_index}:"
            f"leg:{self.leg}"
        )

    @property
    def matched_label(self) -> str:
        """Cross-arm label; matching does not imply shared simulator RNG."""

        return (
            f"matchup:{self.matchup_index}:pair:{self.pair_index}:"
            f"leg:{self.leg}"
        )


def build_match_specs(
    matchups: Sequence[tuple[str, str]],
    *,
    pairs: int,
    base_seed: int,
    candidate_arms: Sequence[tuple[str, str]] = APPROVED_CANDIDATE_ARMS,
) -> tuple[MatchSpec, ...]:
    """Return two candidate arms for every matched seat-swapped label."""

    if pairs < 1:
        raise ValueError("pairs must be positive")
    arms = tuple(candidate_arms)
    if tuple(arm for arm, _policy in arms) != ("baseline", "search"):
        raise ValueError(
            "candidate arms must be exactly baseline then search"
        )
    if any(not policy_key for _arm, policy_key in arms):
        raise ValueError("candidate arm policies must be non-empty")
    specs: list[MatchSpec] = []
    for matchup_index, (candidate_deck, reference_deck) in enumerate(matchups):
        for pair_index in range(pairs):
            policy_seed = base_seed + matchup_index * 1_000_003 + pair_index
            for leg, candidate_seat in enumerate((0, 1)):
                for candidate_arm, candidate_policy_key in arms:
                    specs.append(
                        MatchSpec(
                            candidate_arm=candidate_arm,
                            candidate_policy_key=candidate_policy_key,
                            matchup_index=matchup_index,
                            pair_index=pair_index,
                            leg=leg,
                            policy_seed=policy_seed,
                            candidate_seat=candidate_seat,
                            candidate_deck_path=candidate_deck,
                            reference_deck_path=reference_deck,
                        )
                    )
    return tuple(specs)


class PolicyTelemetry:
    """Small runtime observer over already-exposed policy diagnostics."""

    def __init__(self, *, policy_key: str, role: str) -> None:
        self.policy_key = policy_key
        self.role = role
        self.deck_requests = 0
        self.decisions = 0
        self.invalid_selections = 0
        self.callback_errors: list[dict[str, str]] = []
        self.telemetry_errors: list[dict[str, str]] = []
        self.fallbacks = 0
        self.fallback_reason_counts: Counter[str] = Counter()
        self.fallback_error_type_counts: Counter[str] = Counter()
        self.fallback_error_examples: list[dict[str, str]] = []
        self.attack_selections = 0
        self.decision_latencies: list[float] = []
        self.search_applicable = False
        self.search_decisions = 0
        self.search_outcomes: Counter[str] = Counter()
        self.opportunity_observations = 0
        self.search_opportunities = 0
        self.decision_diagnostic_override_flags = 0
        self.trace_confirmed_overrides = 0
        self.trace_confirmed_override_records: list[dict[str, Any]] = []
        self.override_predicate_comparisons = 0
        self.override_predicate_mismatches = 0
        self.budget_exhaustions = 0
        self.search_trace_latencies: list[float] = []
        self.search_budget_configs: Counter[tuple[Any, ...]] = Counter()
        self.native_steps = 0
        self.worlds_started = 0
        self.worlds_completed = 0
        self.chance_statuses: Counter[str] = Counter()
        self.chance_methods: Counter[str] = Counter()
        self.stochastic_leaf_count = 0
        self.stochastic_coverage_sum = 0.0
        self.candidate_chance_analysis_count = 0
        self.candidate_chance_attempted = 0
        self.candidate_chance_certificates = 0
        self.candidate_chance_rejected = 0
        self.candidate_chance_comparable_pairs = 0
        self.candidate_chance_dominance_pairs = 0
        self.candidate_chance_reordered = 0
        self.candidate_chance_rejection_reasons: Counter[str] = Counter()
        self.nonterminal_attack_evaluation_attempts = 0
        self.nonterminal_attack_evaluation_successes = 0
        self.heuristic_trace_records: list[str] = []

    def record_error(self, exc: Exception) -> None:
        self.callback_errors.append(
            {"type": type(exc).__name__, "message": str(exc)}
        )

    def record_telemetry_error(self, exc: Exception) -> None:
        self.telemetry_errors.append(
            {"type": type(exc).__name__, "message": str(exc)}
        )

    def _record_trace(self, policy: Policy) -> bool | None:
        pipeline = getattr(policy, "last_pipeline_result", None)
        if pipeline is None:
            return None
        search = pipeline.search
        trace = search.trace
        self.opportunity_observations += 1
        if search.gate.should_search:
            self.search_opportunities += 1
        self.search_trace_latencies.append(float(trace.elapsed_seconds))
        budget = trace.budget_config
        self.search_budget_configs[
            (
                float(budget.wall_time_seconds),
                int(budget.native_step_limit),
                int(budget.world_limit),
                int(budget.candidate_limit),
                int(budget.prompt_depth_limit),
            )
        ] += 1
        self.native_steps += int(trace.budget_usage.native_steps)
        self.worlds_started += int(trace.budget_usage.worlds_started)
        self.worlds_completed += int(trace.budget_usage.worlds_completed)

        budget_codes = tuple(trace.fallback_reason) + tuple(
            reason.code for reason in trace.structured_reasons
        )
        if trace.outcome == SearchOutcome.SEARCH_TIMEOUT or any(
            "budget_exhausted" in code
            or "exceeds_budget" in code
            or "search_timeout" in code
            for code in budget_codes
        ):
            self.budget_exhaustions += 1

        attack_candidates = {
            candidate.candidate_id
            for candidate in trace.candidates
            if "option:attack" in candidate.role_tags
        }
        for leaf in trace.leaf_evaluations:
            status = _enum_value(leaf.chance_status)
            self.chance_statuses[status] += 1
            if leaf.chance_method is not None:
                self.chance_methods[_enum_value(leaf.chance_method)] += 1
            if leaf.chance_status != ChanceStatus.DETERMINISTIC:
                self.stochastic_leaf_count += 1
                self.stochastic_coverage_sum += float(leaf.chance_coverage)
            root_outcome = _enum_value(
                getattr(leaf, "root_outcome_class", None)
            )
            terminal_root_outcomes = {
                "proven_terminal_win",
                "proven_terminal_draw",
                "proven_terminal_loss",
            }
            if (
                leaf.candidate_id in attack_candidates
                and leaf.terminal_result is None
                and root_outcome not in terminal_root_outcomes
            ):
                self.nonterminal_attack_evaluation_attempts += 1
                if leaf.failure_code is None and leaf.utility is not None:
                    self.nonterminal_attack_evaluation_successes += 1

        chance_analysis = getattr(trace, "candidate_chance_analysis", None)
        if chance_analysis is not None:
            self.candidate_chance_analysis_count += 1
            self.candidate_chance_attempted += int(
                chance_analysis.attempted_count
            )
            self.candidate_chance_certificates += int(
                chance_analysis.certificate_count
            )
            self.candidate_chance_rejected += int(
                chance_analysis.rejected_count
            )
            self.candidate_chance_comparable_pairs += int(
                chance_analysis.comparable_pair_count
            )
            self.candidate_chance_dominance_pairs += int(
                chance_analysis.dominance_pair_count
            )
            self.candidate_chance_reordered += int(
                chance_analysis.reordered_candidate_count
            )
            for candidate in chance_analysis.candidates:
                if _enum_value(candidate.disposition) != "record":
                    self.candidate_chance_rejection_reasons.update(
                        candidate.reason_codes
                    )

        trace_confirms_override = (
            trace.outcome == SearchOutcome.SEARCH_OVERRIDE
        )
        if trace_confirms_override:
            self.trace_confirmed_overrides += 1
            self.trace_confirmed_override_records.append(
                {
                    "decision_index": self.decisions,
                    "root_observation_fingerprint": (
                        trace.root_observation_fingerprint
                    ),
                    "search_trace_fingerprint": trace.fingerprint,
                    "heuristic_candidate_id": trace.heuristic_baseline,
                    "chosen_candidate_id": trace.chosen_candidate,
                    "override_basis": _enum_value(trace.override_basis),
                    "evidence_class": _enum_value(
                        trace.override_evidence_class
                    ),
                    "reason_codes": list(trace.override_reason),
                }
            )
        return trace_confirms_override

    def record_decision(
        self,
        *,
        parsed: Any,
        decision: Decision,
        elapsed_seconds: float,
        policy: Policy,
    ) -> None:
        self.decisions += 1
        self.decision_latencies.append(float(elapsed_seconds))
        prompt = parsed.actionable_prompt
        if prompt is not None and any(
            isinstance(prompt.options[index], AttackOption)
            for index in decision.selected_indices
            if (
                isinstance(index, int)
                and not isinstance(index, bool)
                and 0 <= index < len(prompt.options)
            )
        ):
            self.attack_selections += 1

        diagnostics = decision.diagnostics
        outcome = diagnostics.get("search_outcome")
        if outcome is not None:
            self.search_applicable = True
            self.search_decisions += 1
            self.search_outcomes[str(outcome)] += 1
        if hasattr(policy, "last_pipeline_result"):
            self.search_applicable = True
        is_fallback = bool(
            diagnostics.get("fallback")
            or diagnostics.get("search_fallback")
            or outcome == SearchOutcome.FALLBACK.value
        )
        if is_fallback:
            self.fallbacks += 1
            raw_reason = diagnostics.get("search_fallback") or diagnostics.get(
                "fallback"
            )
            reason = (
                "unspecified"
                if raw_reason is None
                or raw_reason is False
                or raw_reason == ""
                else "fallback_flag"
                if raw_reason is True
                else str(raw_reason)
            )
            self.fallback_reason_counts[reason] += 1
            error_type = diagnostics.get("search_error_type")
            error_message = diagnostics.get("search_error")
            if error_type is not None and error_type != "":
                self.fallback_error_type_counts[str(error_type)] += 1
            if error_message is not None and error_message != "":
                example = {
                    "reason": reason,
                    "error_type": str(error_type or "unspecified"),
                    "message": str(error_message),
                }
                if (
                    example not in self.fallback_error_examples
                    and len(self.fallback_error_examples) < 20
                ):
                    self.fallback_error_examples.append(example)
        decision_diagnostic_override = (
            diagnostics.get("search_override") is True
        )
        if decision_diagnostic_override:
            self.decision_diagnostic_override_flags += 1
        trace_confirms_override = self._record_trace(policy)
        if trace_confirms_override is not None:
            self.override_predicate_comparisons += 1
            if decision_diagnostic_override != trace_confirms_override:
                self.override_predicate_mismatches += 1
        baseline_result = getattr(policy, "last_result", None)
        heuristic_trace = getattr(baseline_result, "decision_trace", None)
        if heuristic_trace is not None:
            self.heuristic_trace_records.append(heuristic_trace.to_json())

    def to_payload(self) -> dict[str, Any]:
        opportunity_rate = _safe_rate(
            self.search_opportunities,
            self.search_decisions,
        )
        decision_diagnostic_override_rate = _safe_rate(
            self.decision_diagnostic_override_flags,
            self.search_decisions,
        )
        trace_confirmed_override_rate = _safe_rate(
            self.trace_confirmed_overrides,
            self.opportunity_observations,
        )
        return {
            "policy": self.policy_key,
            "role": self.role,
            "deck_requests": self.deck_requests,
            "decisions": self.decisions,
            "invalid_selections": self.invalid_selections,
            "callback_errors": list(self.callback_errors),
            "telemetry_errors": list(self.telemetry_errors),
            "telemetry_integrity_complete": not self.telemetry_errors,
            "fallback_count": self.fallbacks,
            "fallback_rate": _safe_rate(self.fallbacks, self.decisions),
            "fallback_diagnostics": {
                "reason_counts": dict(
                    sorted(self.fallback_reason_counts.items())
                ),
                "error_type_counts": dict(
                    sorted(self.fallback_error_type_counts.items())
                ),
                "error_examples": list(self.fallback_error_examples),
            },
            "attack_selection_count": self.attack_selections,
            "decision_latency": _latency_summary(self.decision_latencies),
            "heuristic_trace_count": len(self.heuristic_trace_records),
            "heuristic_trace_fingerprints": [
                json.loads(record)["trace_fingerprint"]
                for record in self.heuristic_trace_records
            ],
            "search": {
                "available": self.search_applicable,
                "decision_count": self.search_decisions,
                "outcome_counts": dict(sorted(self.search_outcomes.items())),
                "opportunity_observation_count": (
                    self.opportunity_observations
                ),
                "opportunity_count": self.search_opportunities,
                "opportunity_rate": opportunity_rate,
                "opportunity_telemetry_coverage": _safe_rate(
                    self.opportunity_observations,
                    self.search_decisions,
                ),
                "decision_diagnostic_override_flag_count": (
                    self.decision_diagnostic_override_flags
                ),
                "decision_diagnostic_override_flag_rate": (
                    decision_diagnostic_override_rate
                ),
                "trace_confirmed_override_count": (
                    self.trace_confirmed_overrides
                ),
                "trace_confirmed_override_rate": (
                    trace_confirmed_override_rate
                ),
                "trace_confirmed_override_records": list(
                    self.trace_confirmed_override_records
                ),
                "override_predicate_comparison_count": (
                    self.override_predicate_comparisons
                ),
                "override_predicate_mismatch_count": (
                    self.override_predicate_mismatches
                ),
                "override_predicate_mismatch_rate": _safe_rate(
                    self.override_predicate_mismatches,
                    self.override_predicate_comparisons,
                ),
                # Backward-compatible aliases retain their exact v2 meaning.
                "override_count": self.decision_diagnostic_override_flags,
                "override_rate": decision_diagnostic_override_rate,
                "override_records": list(
                    self.trace_confirmed_override_records
                ),
                "override_compatibility_aliases": {
                    "override_count": (
                        "decision_diagnostic_override_flag_count"
                    ),
                    "override_rate": (
                        "decision_diagnostic_override_flag_rate"
                    ),
                    "override_records": (
                        "trace_confirmed_override_records"
                    ),
                },
                "budget_exhaustion_count": self.budget_exhaustions,
                "budget_exhaustion_rate": _safe_rate(
                    self.budget_exhaustions,
                    self.opportunity_observations,
                ),
                "budget_configurations": [
                    {
                        "wall_time_seconds": config[0],
                        "native_step_limit": config[1],
                        "world_limit": config[2],
                        "candidate_limit": config[3],
                        "prompt_depth_limit": config[4],
                        "decision_count": count,
                    }
                    for config, count in sorted(
                        self.search_budget_configs.items()
                    )
                ],
                "trace_latency": _latency_summary(
                    self.search_trace_latencies
                ),
                "native_steps": self.native_steps,
                "worlds_started": self.worlds_started,
                "worlds_completed": self.worlds_completed,
            },
            "nonterminal_attack_evaluation": {
                "available": self.search_applicable,
                "attempts": self.nonterminal_attack_evaluation_attempts,
                "successes": self.nonterminal_attack_evaluation_successes,
                "success_rate": _safe_rate(
                    self.nonterminal_attack_evaluation_successes,
                    self.nonterminal_attack_evaluation_attempts,
                ),
                "success_definition": (
                    "nonterminal attack-candidate leaf has no failure code "
                    "and has a utility"
                ),
            },
            "stochastic_evaluation": {
                "available": self.search_applicable,
                "leaf_count": self.stochastic_leaf_count,
                "mean_coverage": _safe_rate(
                    self.stochastic_coverage_sum,
                    self.stochastic_leaf_count,
                ),
                "chance_status_counts": dict(
                    sorted(self.chance_statuses.items())
                ),
                "chance_method_counts": dict(
                    sorted(self.chance_methods.items())
                ),
            },
            "analytic_candidate_chance": {
                "analysis_count": self.candidate_chance_analysis_count,
                "candidate_attempt_count": self.candidate_chance_attempted,
                "certificate_count": self.candidate_chance_certificates,
                "rejected_count": self.candidate_chance_rejected,
                "comparable_pair_count": (
                    self.candidate_chance_comparable_pairs
                ),
                "dominance_pair_count": self.candidate_chance_dominance_pairs,
                "reordered_candidate_count": self.candidate_chance_reordered,
                "rejection_reason_counts": dict(
                    sorted(self.candidate_chance_rejection_reasons.items())
                ),
                "native_leaf_evidence_authority": False,
                "override_authority": False,
                "separate_from_native_leaf_chance": True,
            },
            "counterfactual_quality": {
                "available": False,
                "rescue_count": None,
                "rescue_rate": None,
                "harmful_override_count": None,
                "harmful_override_rate": None,
                "reason": (
                    "CABT executes only the selected action; battle telemetry "
                    "does not expose a ground-truth counterfactual outcome "
                    "for the heuristic alternative"
                ),
            },
        }


class TrackedPolicyAgent:
    """CABT callback that preserves the registered policy contract."""

    def __init__(
        self,
        *,
        policy: Policy,
        deck: Sequence[int],
        definition_index: Any,
        telemetry: PolicyTelemetry,
    ) -> None:
        self.policy = policy
        self.deck = tuple(deck)
        self.definition_index = definition_index
        self.telemetry = telemetry

    def __call__(
        self,
        raw_observation: Mapping[str, Any],
        _configuration: Any = None,
    ) -> list[int]:
        if raw_observation.get("select") is None:
            self.telemetry.deck_requests += 1
            return list(self.deck)
        try:
            parsed = parse_observation(
                raw_observation,
                definition_index=self.definition_index,
            )
            started = time.perf_counter()
            decision = self.policy.decide(parsed)
            elapsed = time.perf_counter() - started
            prompt = parsed.actionable_prompt
            if prompt is None:
                raise RuntimeError(
                    "CABT requested an action without an actionable prompt"
                )
            issues = prompt.validate_selection(decision.selected_indices)
            if issues:
                self.telemetry.invalid_selections += 1
        except Exception as exc:
            self.telemetry.record_error(exc)
            raise
        try:
            self.telemetry.record_decision(
                parsed=parsed,
                decision=decision,
                elapsed_seconds=elapsed,
                policy=self.policy,
            )
        except Exception as exc:
            # Measurement must never change the action returned by a valid
            # registered policy. Preserve the diagnostic failure separately.
            self.telemetry.record_telemetry_error(exc)
        return list(decision.selected_indices)


def _make_policy(
    policy_key: str,
    *,
    deck: Sequence[int],
    cards: Mapping[int, CardDefinition],
    seed: int,
    seat: int,
) -> Policy:
    policy_type = RUNNABLE_POLICIES.get(policy_key)
    if policy_type is None:
        raise ValueError(f"unknown policy {policy_key!r}")
    return policy_type(deck=deck, cards=cards, seed=seed, seat=seat)


def run_match(
    spec: MatchSpec,
    *,
    reference_policy_key: str,
    cards: Mapping[int, CardDefinition],
    definition_index: Any,
    decks: Mapping[str, tuple[int, ...]],
    episode_steps: int,
    env_factory: Callable[..., Any] | None = None,
    collect_full_heuristic_traces: bool = False,
) -> dict[str, Any]:
    """Execute one immutable CABT match and return auditable telemetry."""

    if env_factory is None:
        # Import-time OpenSpiel discovery is noisy even though CABT does not
        # use it. Keep stdout as one valid JSON document; import failures still
        # propagate normally.
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            from kaggle_environments import make

        env_factory = make
    candidate_deck = decks[spec.candidate_deck_path]
    reference_deck = decks[spec.reference_deck_path]
    seats: list[tuple[str, str, tuple[int, ...]]] = [
        ("", "", ()),
        ("", "", ()),
    ]
    seats[spec.candidate_seat] = (
        "candidate",
        spec.candidate_policy_key,
        candidate_deck,
    )
    seats[1 - spec.candidate_seat] = (
        "reference",
        reference_policy_key,
        reference_deck,
    )

    agents: list[TrackedPolicyAgent] = []
    telemetry_by_role: dict[str, PolicyTelemetry] = {}
    for seat, (role, policy_key, deck) in enumerate(seats):
        telemetry = PolicyTelemetry(policy_key=policy_key, role=role)
        policy = _make_policy(
            policy_key,
            deck=deck,
            cards=cards,
            seed=spec.policy_seed,
            seat=seat,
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
        configuration={"episodeSteps": episode_steps},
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
    rewards_are_valid = _terminal_rewards_are_valid(rewards)
    # Kaggle normalizes an episode-step truncation to DONE/DONE with zero
    # rewards.  That is a harness cutoff, not a legally completed CABT game.
    episode_limit_reached = len(steps) >= episode_steps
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
    legal_completion = bool(
        not completion_issues
    )
    candidate_reward = (
        rewards[spec.candidate_seat]
        if rewards_are_valid
        else None
    )
    payload = {
        "match_id": spec.match_id,
        "matched_label": spec.matched_label,
        "candidate_arm": spec.candidate_arm,
        "candidate_policy": spec.candidate_policy_key,
        "reference_policy": reference_policy_key,
        "matchup_index": spec.matchup_index,
        "pair_index": spec.pair_index,
        "leg": spec.leg,
        "policy_seed": spec.policy_seed,
        "candidate_seat": spec.candidate_seat,
        "candidate_deck": spec.candidate_deck_path,
        "reference_deck": spec.reference_deck_path,
        "statuses": statuses,
        "rewards": rewards,
        "rewards_are_valid": rewards_are_valid,
        "candidate_reward": candidate_reward,
        "step_count": len(steps),
        "episode_step_limit": episode_steps,
        "episode_limit_reached": episode_limit_reached,
        "elapsed_seconds": elapsed,
        "legal_completion": legal_completion,
        "completion_issues": completion_issues,
        "environment_exception": environment_exception,
        "candidate": telemetry_by_role["candidate"].to_payload(),
        "reference": telemetry_by_role["reference"].to_payload(),
    }
    if collect_full_heuristic_traces:
        payload["_heuristic_trace_records"] = tuple(
            record
            for role in ("candidate", "reference")
            for record in telemetry_by_role[role].heuristic_trace_records
        )
    return payload


def _sum_nested_policy_metrics(
    matches: Sequence[Mapping[str, Any]],
    role: str,
) -> dict[str, Any]:
    payloads = [match[role] for match in matches]
    decisions = sum(int(payload["decisions"]) for payload in payloads)
    fallbacks = sum(int(payload["fallback_count"]) for payload in payloads)
    invalid = sum(int(payload["invalid_selections"]) for payload in payloads)
    callback_errors = sum(
        len(payload["callback_errors"]) for payload in payloads
    )
    telemetry_errors = sum(
        len(payload.get("telemetry_errors", ())) for payload in payloads
    )
    fallback_reasons: Counter[str] = Counter()
    fallback_error_types: Counter[str] = Counter()
    fallback_error_examples: list[dict[str, str]] = []
    for payload in payloads:
        diagnostics = payload.get("fallback_diagnostics", {})
        fallback_reasons.update(diagnostics.get("reason_counts", {}))
        fallback_error_types.update(
            diagnostics.get("error_type_counts", {})
        )
        for example in diagnostics.get("error_examples", ()):
            if (
                example not in fallback_error_examples
                and len(fallback_error_examples) < 20
            ):
                fallback_error_examples.append(dict(example))
    search_payloads = [payload["search"] for payload in payloads]
    search_decisions = sum(
        int(payload["decision_count"]) for payload in search_payloads
    )
    opportunities_observed = sum(
        int(payload["opportunity_observation_count"])
        for payload in search_payloads
    )
    opportunities = sum(
        int(payload["opportunity_count"]) for payload in search_payloads
    )
    decision_diagnostic_override_flags = sum(
        int(
            payload.get(
                "decision_diagnostic_override_flag_count",
                payload.get("override_count", 0),
            )
        )
        for payload in search_payloads
    )
    trace_confirmed_overrides = sum(
        int(
            payload.get(
                "trace_confirmed_override_count",
                len(payload.get("override_records", ())),
            )
        )
        for payload in search_payloads
    )
    override_predicate_comparisons = sum(
        int(payload.get("override_predicate_comparison_count", 0))
        for payload in search_payloads
    )
    override_predicate_mismatches = sum(
        int(payload.get("override_predicate_mismatch_count", 0))
        for payload in search_payloads
    )
    attack_attempts = sum(
        int(payload["nonterminal_attack_evaluation"]["attempts"])
        for payload in payloads
    )
    attack_successes = sum(
        int(payload["nonterminal_attack_evaluation"]["successes"])
        for payload in payloads
    )
    stochastic_leaves = sum(
        int(payload["stochastic_evaluation"]["leaf_count"])
        for payload in payloads
    )
    stochastic_weighted_coverage = sum(
        float(payload["stochastic_evaluation"]["mean_coverage"] or 0.0)
        * int(payload["stochastic_evaluation"]["leaf_count"])
        for payload in payloads
    )
    analytic_payloads = [
        payload.get("analytic_candidate_chance", {}) for payload in payloads
    ]
    analytic_rejection_reasons: Counter[str] = Counter()
    for payload in analytic_payloads:
        analytic_rejection_reasons.update(
            payload.get("rejection_reason_counts", {})
        )
    decision_latency_count = sum(
        int(payload["decision_latency"]["count"]) for payload in payloads
    )
    decision_latency_total = sum(
        float(payload["decision_latency"]["total_seconds"])
        for payload in payloads
    )
    search_latency_count = sum(
        int(payload["trace_latency"]["count"])
        for payload in search_payloads
    )
    search_latency_total = sum(
        float(payload["trace_latency"]["total_seconds"])
        for payload in search_payloads
    )
    return {
        "policy": payloads[0]["policy"] if payloads else None,
        "decisions": decisions,
        "invalid_selection_count": invalid,
        "callback_error_count": callback_errors,
        "telemetry_error_count": telemetry_errors,
        "fallback_count": fallbacks,
        "fallback_rate": _safe_rate(fallbacks, decisions),
        "fallback_diagnostics": {
            "reason_counts": dict(sorted(fallback_reasons.items())),
            "error_type_counts": dict(
                sorted(fallback_error_types.items())
            ),
            "error_examples": fallback_error_examples,
        },
        "decision_latency": {
            "count": decision_latency_count,
            "total_seconds": decision_latency_total,
            "mean_seconds": _safe_rate(
                decision_latency_total,
                decision_latency_count,
            ),
            "max_seconds": max(
                (
                    float(payload["decision_latency"]["max_seconds"])
                    for payload in payloads
                    if payload["decision_latency"]["max_seconds"] is not None
                ),
                default=None,
            ),
        },
        "search_opportunity_observation_count": opportunities_observed,
        "search_decision_count": search_decisions,
        "search_opportunity_count": opportunities,
        "search_opportunity_rate": _safe_rate(
            opportunities,
            search_decisions,
        ),
        "search_opportunity_telemetry_coverage": _safe_rate(
            opportunities_observed,
            search_decisions,
        ),
        "decision_diagnostic_override_flag_count": (
            decision_diagnostic_override_flags
        ),
        "decision_diagnostic_override_flag_rate": _safe_rate(
            decision_diagnostic_override_flags,
            search_decisions,
        ),
        "trace_confirmed_override_count": trace_confirmed_overrides,
        "trace_confirmed_override_rate": _safe_rate(
            trace_confirmed_overrides,
            opportunities_observed,
        ),
        "override_predicate_comparison_count": (
            override_predicate_comparisons
        ),
        "override_predicate_mismatch_count": (
            override_predicate_mismatches
        ),
        "override_predicate_mismatch_rate": _safe_rate(
            override_predicate_mismatches,
            override_predicate_comparisons,
        ),
        # Backward-compatible aliases retain their exact v2 meaning.
        "override_count": decision_diagnostic_override_flags,
        "override_rate": _safe_rate(
            decision_diagnostic_override_flags,
            search_decisions,
        ),
        "override_compatibility_aliases": {
            "override_count": "decision_diagnostic_override_flag_count",
            "override_rate": "decision_diagnostic_override_flag_rate",
        },
        "budget_exhaustion_count": sum(
            int(payload["budget_exhaustion_count"])
            for payload in search_payloads
        ),
        "search_trace_latency": {
            "count": search_latency_count,
            "total_seconds": search_latency_total,
            "mean_seconds": _safe_rate(
                search_latency_total,
                search_latency_count,
            ),
            "max_seconds": max(
                (
                    float(payload["trace_latency"]["max_seconds"])
                    for payload in search_payloads
                    if payload["trace_latency"]["max_seconds"] is not None
                ),
                default=None,
            ),
        },
        "nonterminal_attack_evaluation_attempts": attack_attempts,
        "nonterminal_attack_evaluation_successes": attack_successes,
        "nonterminal_attack_evaluation_success_rate": _safe_rate(
            attack_successes,
            attack_attempts,
        ),
        "stochastic_evaluation_leaf_count": stochastic_leaves,
        "stochastic_evaluation_mean_coverage": _safe_rate(
            stochastic_weighted_coverage,
            stochastic_leaves,
        ),
        "analytic_candidate_chance": {
            "analysis_count": sum(
                int(payload.get("analysis_count", 0))
                for payload in analytic_payloads
            ),
            "candidate_attempt_count": sum(
                int(payload.get("candidate_attempt_count", 0))
                for payload in analytic_payloads
            ),
            "certificate_count": sum(
                int(payload.get("certificate_count", 0))
                for payload in analytic_payloads
            ),
            "rejected_count": sum(
                int(payload.get("rejected_count", 0))
                for payload in analytic_payloads
            ),
            "comparable_pair_count": sum(
                int(payload.get("comparable_pair_count", 0))
                for payload in analytic_payloads
            ),
            "dominance_pair_count": sum(
                int(payload.get("dominance_pair_count", 0))
                for payload in analytic_payloads
            ),
            "reordered_candidate_count": sum(
                int(payload.get("reordered_candidate_count", 0))
                for payload in analytic_payloads
            ),
            "rejection_reason_counts": dict(
                sorted(analytic_rejection_reasons.items())
            ),
            "native_leaf_evidence_authority": False,
            "override_authority": False,
            "separate_from_native_leaf_chance": True,
        },
        "rescue_rate": None,
        "harmful_override_rate": None,
    }


def summarize_matches(matches: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize one candidate arm without inventing counterfactual labels."""

    legal = [match for match in matches if match["legal_completion"]]
    candidate_rewards = [
        float(match["candidate_reward"])
        for match in legal
        if match["candidate_reward"] is not None
    ]
    candidate_wins = sum(reward > 0 for reward in candidate_rewards)
    reference_wins = sum(reward < 0 for reward in candidate_rewards)
    draws = sum(reward == 0 for reward in candidate_rewards)
    pair_legs: dict[tuple[str, int, int], list[Mapping[str, Any]]] = {}
    for match in matches:
        key = (
            str(match.get("candidate_arm", "candidate")),
            int(match["matchup_index"]),
            int(match["pair_index"]),
        )
        pair_legs.setdefault(key, []).append(match)
    complete_pairs = sum(
        len(legs) == 2
        and {int(leg["leg"]) for leg in legs} == {0, 1}
        and {int(leg["candidate_seat"]) for leg in legs} == {0, 1}
        and all(
            int(leg["candidate_seat"]) == int(leg["leg"])
            and leg["legal_completion"]
            for leg in legs
        )
        for legs in pair_legs.values()
    )
    completion_issues = Counter(
        issue
        for match in matches
        for issue in match.get("completion_issues", ())
    )
    candidate_arms = tuple(
        sorted({str(match.get("candidate_arm", "candidate")) for match in matches})
    )
    candidate_policies = tuple(
        sorted(
            {
                str(
                    match["candidate_policy"]
                    if match.get("candidate_policy") is not None
                    else match["candidate"]["policy"]
                )
                for match in matches
            }
        )
    )
    return {
        "candidate_arm": candidate_arms[0] if len(candidate_arms) == 1 else None,
        "candidate_policy": (
            candidate_policies[0] if len(candidate_policies) == 1 else None
        ),
        "matches_scheduled": len(matches),
        "legal_completions": len(legal),
        "legal_completion_rate": _safe_rate(len(legal), len(matches)),
        "completion_issue_counts": dict(sorted(completion_issues.items())),
        "seat_swapped_pairs_scheduled": len(pair_legs),
        "seat_swapped_pairs_completed": complete_pairs,
        "candidate_wins": candidate_wins,
        "reference_wins": reference_wins,
        "draws": draws,
        "candidate_mean_reward": (
            statistics.fmean(candidate_rewards)
            if candidate_rewards
            else None
        ),
        "win_differential": _safe_rate(
            candidate_wins - reference_wins,
            len(candidate_rewards),
        ),
        "win_differential_definition": (
            "(candidate wins - reference wins) / legally completed matches; "
            "diagnostic only because simulator random numbers are unpaired"
        ),
        "candidate": _sum_nested_policy_metrics(matches, "candidate"),
        "reference": _sum_nested_policy_metrics(matches, "reference"),
        "counterfactual_quality": {
            "available": False,
            "rescue_rate": None,
            "harmful_override_rate": None,
            "reason": (
                "selected-action battles do not label the unexecuted baseline "
                "branch; use semantic decision cases for those outcomes"
            ),
        },
    }


def summarize_matrix(
    matches: Sequence[Mapping[str, Any]],
    *,
    candidate_arms: Sequence[tuple[str, str]] = APPROVED_CANDIDATE_ARMS,
) -> dict[str, Any]:
    """Compare matched arm labels while explicitly withholding a CRN claim."""

    arms = tuple(candidate_arms)
    arm_names = tuple(arm for arm, _policy in arms)
    by_arm = {
        arm: tuple(
            match
            for match in matches
            if str(match.get("candidate_arm")) == arm
        )
        for arm in arm_names
    }
    label_groups: dict[tuple[int, int, int], list[Mapping[str, Any]]] = {}
    for match in matches:
        key = (
            int(match["matchup_index"]),
            int(match["pair_index"]),
            int(match["leg"]),
        )
        label_groups.setdefault(key, []).append(match)

    def label_is_matched(group: Sequence[Mapping[str, Any]]) -> bool:
        if {str(match.get("candidate_arm")) for match in group} != set(
            arm_names
        ):
            return False
        expected_policy_by_arm = dict(arms)
        if any(
            str(match.get("candidate_policy"))
            != expected_policy_by_arm.get(str(match.get("candidate_arm")))
            or int(match["candidate_seat"]) != int(match["leg"])
            for match in group
        ):
            return False
        labels = {
            (
                str(match.get("candidate_deck")),
                str(match.get("reference_deck")),
                str(match.get("reference_policy")),
                int(match["candidate_seat"]),
                int(match["policy_seed"]),
            )
            for match in group
        }
        return len(group) == len(arms) and len(labels) == 1

    matched_groups = tuple(
        group for group in label_groups.values() if label_is_matched(group)
    )
    legal = tuple(match for match in matches if match["legal_completion"])
    completion_issues = Counter(
        issue
        for match in matches
        for issue in match.get("completion_issues", ())
    )
    arm_summaries = {
        arm: summarize_matches(by_arm[arm]) for arm in arm_names
    }
    completed_matched_groups = tuple(
        group
        for group in matched_groups
        if all(match["legal_completion"] for match in group)
    )
    common_rewards = {
        arm: tuple(
            float(match["candidate_reward"])
            for group in completed_matched_groups
            for match in group
            if str(match.get("candidate_arm")) == arm
            and match.get("candidate_reward") is not None
        )
        for arm in arm_names
    }

    def common_win_differential(arm: str) -> float | None:
        rewards = common_rewards.get(arm, ())
        return _safe_rate(
            sum(reward > 0 for reward in rewards)
            - sum(reward < 0 for reward in rewards),
            len(rewards),
        )

    baseline_differential = common_win_differential("baseline")
    search_differential = common_win_differential("search")
    return {
        "matches_scheduled": len(matches),
        "legal_completions": len(legal),
        "legal_completion_rate": _safe_rate(len(legal), len(matches)),
        "completion_issue_counts": dict(sorted(completion_issues.items())),
        "matched_arm_labels_scheduled": len(label_groups),
        "matched_arm_labels_verified": len(matched_groups),
        "matched_arm_labels_completed": sum(
            all(match["legal_completion"] for match in group)
            for group in matched_groups
        ),
        "matched_arm_label_mismatch_count": (
            len(label_groups) - len(matched_groups)
        ),
        "arms": arm_summaries,
        "comparison": {
            "baseline_arm": "baseline",
            "search_arm": "search",
            "common_completed_label_count": len(completed_matched_groups),
            "baseline_win_differential": baseline_differential,
            "search_win_differential": search_differential,
            "search_minus_baseline_win_differential": (
                float(search_differential) - float(baseline_differential)
                if search_differential is not None
                and baseline_differential is not None
                else None
            ),
            "common_random_numbers": False,
            "interpretation": (
                "diagnostic policy comparison over labels completed legally "
                "in both arms, matched on decks, seat, and policy seed; "
                "simulator random numbers are uncontrolled"
            ),
        },
        "counterfactual_quality": {
            "available": False,
            "rescue_rate": None,
            "harmful_override_rate": None,
            "reason": (
                "the two policy arms are separate uncontrolled CABT battles, "
                "not counterfactual executions of one simulator trajectory"
            ),
        },
    }


def _validated_decks(
    matchups: Sequence[tuple[str, str]],
    cards: Mapping[int, CardDefinition],
) -> dict[str, tuple[int, ...]]:
    result: dict[str, tuple[int, ...]] = {}
    for raw_path in dict.fromkeys(
        path for matchup in matchups for path in matchup
    ):
        path = _repo_input_path(raw_path)
        deck = tuple(load_deck(path))
        errors = validate_deck(deck, cards)
        if errors:
            raise ValueError(f"invalid deck {path}: {'; '.join(errors)}")
        result[raw_path] = deck
    return result


def run_matrix(
    *,
    matchups: Sequence[tuple[str, str]],
    pairs: int,
    base_seed: int,
    candidate_arms: Sequence[tuple[str, str]],
    reference_policy_key: str,
    episode_steps: int,
    card_db_path: str,
) -> dict[str, Any]:
    cards = load_card_db(_repo_input_path(card_db_path))
    definition_index = build_definition_link_index(cards)
    decks = _validated_decks(matchups, cards)
    arms = tuple(candidate_arms)
    specs = build_match_specs(
        matchups,
        pairs=pairs,
        base_seed=base_seed,
        candidate_arms=arms,
    )
    matches = [
        run_match(
            spec,
            reference_policy_key=reference_policy_key,
            cards=cards,
            definition_index=definition_index,
            decks=decks,
            episode_steps=episode_steps,
        )
        for spec in specs
    ]
    approved_policies = bool(
        arms == APPROVED_CANDIDATE_ARMS
        and reference_policy_key == APPROVED_REFERENCE_POLICY
    )
    approved_evaluation = bool(
        approved_policies
        and tuple(matchups) == DEFAULT_MATCHUPS
        and pairs == 2
        and len(specs) == 24
    )
    return {
        "report_version": REPORT_VERSION,
        "candidate_arms": [
            {"arm": arm, "policy": policy_key}
            for arm, policy_key in arms
        ],
        "reference_policy": reference_policy_key,
        "matrix_config": {
            "pairs_per_matchup": pairs,
            "matchup_count": len(matchups),
            "candidate_arm_count": len(arms),
            "scheduled_games": len(specs),
            "episode_step_limit": episode_steps,
            "approved_policy_arms": approved_policies,
            "approved_policy_matrix": approved_evaluation,
        },
        "matchups": [
            {
                "candidate_deck": candidate_deck,
                "candidate_deck_fingerprint": _deck_fingerprint(
                    decks[candidate_deck]
                ),
                "reference_deck": reference_deck,
                "reference_deck_fingerprint": _deck_fingerprint(
                    decks[reference_deck]
                ),
            }
            for candidate_deck, reference_deck in matchups
        ],
        "randomness_contract": {
            "policy_base_seed_controlled": True,
            "same_policy_base_seed_across_swapped_legs": True,
            "same_policy_base_seed_across_candidate_arms": True,
            "same_reference_policy_across_candidate_arms": True,
            "matched_across_candidate_arms_on": [
                "candidate_deck",
                "reference_deck",
                "candidate_seat",
                "policy_seed",
            ],
            "identical_policy_trajectory_claimed": False,
            "base_seed": base_seed,
            "simulator_rng_controlled": False,
            "simulator_seed": None,
            "common_random_numbers": False,
            "pairing": "matched_labels_and_seat_swaps_without_crn",
            "reason": (
                "the immutable CABT battle_start/battle_select ABI exposes no "
                "simulator seed; candidate arms are separate battles"
            ),
        },
        "summary": summarize_matrix(matches, candidate_arms=arms),
        "matches": matches,
    }


def run_heuristic_grind_manifest(
    manifest_path: str | Path,
    *,
    episode_steps: int,
    card_db_path: str,
    env_factory: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Execute a versioned heuristic-only schedule and retain full traces."""

    manifest = load_heuristic_grind_manifest(
        _repo_input_path(manifest_path)
    )
    cards = load_card_db(_repo_input_path(card_db_path))
    definition_index = build_definition_link_index(cards)
    matchups = tuple(
        (job.candidate_deck, job.reference_deck)
        for job in manifest.jobs
    )
    decks = _validated_decks(matchups, cards)
    matches: list[dict[str, Any]] = []
    traces: list[str] = []
    for job_index, job in enumerate(manifest.jobs):
        spec = MatchSpec(
            candidate_arm=job.suite,
            candidate_policy_key=job.candidate_policy,
            matchup_index=job.matchup_index,
            pair_index=job.policy_seed,
            leg=job.candidate_seat,
            policy_seed=job.policy_seed,
            candidate_seat=job.candidate_seat,
            candidate_deck_path=job.candidate_deck,
            reference_deck_path=job.reference_deck,
        )
        match = run_match(
            spec,
            reference_policy_key=job.reference_policy,
            cards=cards,
            definition_index=definition_index,
            decks=decks,
            episode_steps=episode_steps,
            env_factory=env_factory,
            collect_full_heuristic_traces=True,
        )
        traces.extend(match.pop("_heuristic_trace_records", ()))
        match["manifest_job_id"] = job.job_id
        match["manifest_job_index"] = job_index
        matches.append(match)
    candidate_decisions = sum(
        int(match["candidate"]["decisions"]) for match in matches
    )
    trace_fingerprints = tuple(
        json.loads(record)["trace_fingerprint"] for record in traces
    )
    report = {
        "report_version": "heuristic-grind-report.v1",
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "candidate_policy": manifest.candidate_policy,
        "excluded_policies": list(manifest.excluded_policies),
        "scheduled_games": len(manifest.jobs),
        "completed_match_records": len(matches),
        "episode_step_limit": episode_steps,
        "randomness_contract": {
            "policy_seeds_controlled": True,
            "policy_seeds": list(manifest.policy_seeds),
            "both_seats": True,
            "simulator_rng_controlled": False,
            "common_random_numbers": False,
            "interpretation": (
                "fixed manifest and seat balance; CABT simulator RNG is "
                "uncontrolled"
            ),
        },
        "trace_contract": {
            "format": "heuristic-decision-trace.v2.ndjson",
            "candidate_decision_count": candidate_decisions,
            "full_trace_count": len(traces),
            "complete": len(traces) == candidate_decisions,
            "fingerprints": list(trace_fingerprints),
        },
        "summary": {
            "legal_completion_count": sum(
                bool(match["legal_completion"]) for match in matches
            ),
            "invalid_selection_count": sum(
                int(match["candidate"]["invalid_selections"])
                for match in matches
            ),
            "systemic_fallback_count": sum(
                int(match["candidate"]["fallback_count"])
                for match in matches
            ),
        },
        "matches": matches,
    }
    return report, tuple(traces)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small seat-swapped CABT matrix without changing or seeding "
            "the production simulator."
        )
    )
    parser.add_argument(
        "--baseline-policy",
        choices=sorted(RUNNABLE_POLICIES),
        default="strategic",
        help="candidate policy for the baseline arm",
    )
    parser.add_argument(
        "--search-policy",
        choices=sorted(RUNNABLE_POLICIES),
        default="strategic_search",
        help="candidate policy for the search arm",
    )
    parser.add_argument(
        "--reference-policy",
        choices=sorted(RUNNABLE_POLICIES),
        default=APPROVED_REFERENCE_POLICY,
        help="common opponent policy used by both candidate arms",
    )
    parser.add_argument(
        "--matchup",
        action="append",
        nargs=2,
        metavar=("CANDIDATE_DECK", "REFERENCE_DECK"),
        help=(
            "repeat for each deck matchup; defaults to three small, "
            "strategically different project matchups"
        ),
    )
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-steps", type=int, default=10_000)
    parser.add_argument("--card-db", default="data/EN_Card_Data.csv")
    parser.add_argument(
        "--out",
        type=Path,
        help="optional JSON output path; stdout is always emitted",
    )
    parser.add_argument(
        "--heuristic-manifest",
        type=Path,
        help=(
            "run a validated heuristic-only manifest; requires --out and "
            "writes full decision traces beside the report"
        ),
    )
    parser.add_argument(
        "--trace-out",
        type=Path,
        help="NDJSON trace path for --heuristic-manifest",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.pairs < 1:
        raise SystemExit("--pairs must be positive")
    if args.episode_steps < 1:
        raise SystemExit("--episode-steps must be positive")
    if args.heuristic_manifest is not None:
        if args.out is None:
            raise SystemExit("--heuristic-manifest requires --out")
        report, traces = run_heuristic_grind_manifest(
            args.heuristic_manifest,
            episode_steps=args.episode_steps,
            card_db_path=args.card_db,
        )
        rendered = json.dumps(report, indent=2, sort_keys=True)
        print(rendered)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
        trace_out = args.trace_out or args.out.with_suffix(".traces.ndjson")
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        trace_out.write_text("".join(record + "\n" for record in traces))
        return 0
    matchups = tuple(
        (str(candidate), str(reference))
        for candidate, reference in (args.matchup or DEFAULT_MATCHUPS)
    )
    report = run_matrix(
        matchups=matchups,
        pairs=args.pairs,
        base_seed=args.seed,
        candidate_arms=(
            ("baseline", args.baseline_policy),
            ("search", args.search_policy),
        ),
        reference_policy_key=args.reference_policy,
        episode_steps=args.episode_steps,
        card_db_path=args.card_db,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
