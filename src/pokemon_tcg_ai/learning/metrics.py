"""Strict seat-balanced evaluation records and paired policy comparisons."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping

from .contracts import LearningContractError, canonical_fingerprint


SEAT_BALANCED_METRICS_VERSION = "seat-balanced-metrics.v2"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class EvaluationValidationError(LearningContractError):
    """Raised when purported match evidence is incomplete or unpaired."""


class GameOutcome(str, Enum):
    WIN = "win"
    DRAW = "draw"
    LOSS = "loss"

    @property
    def utility(self) -> float:
        if self is GameOutcome.WIN:
            return 1.0
        if self is GameOutcome.LOSS:
            return -1.0
        return 0.0

    @property
    def score(self) -> float:
        return (self.utility + 1.0) / 2.0


@dataclass(frozen=True, kw_only=True)
class EvaluationGame:
    """One completed game from the evaluated policy's perspective."""

    game_id: str
    scenario_id: str
    split_unit_id: str
    policy_id: str
    opponent_policy_id: str
    policy_artifact_fingerprint: str
    policy_configuration_fingerprint: str
    opponent_artifact_fingerprint: str
    opponent_configuration_fingerprint: str
    policy_seat: int
    randomization_group: str
    seed: int
    deck_fingerprint: str
    deck_profile_fingerprint: str
    deck_definition_fingerprint: str
    opponent_deck_fingerprint: str
    opponent_deck_profile_fingerprint: str
    opponent_deck_definition_fingerprint: str
    trace_fingerprint: str
    replay_fingerprint: str
    outcome: GameOutcome
    decision_count: int = 0
    fallback_count: int = 0
    illegal_decisions: int = 0
    hard_oracle_decisions: int = 0
    hard_oracle_violations: int = 0

    def __post_init__(self) -> None:
        strings = (
            self.game_id,
            self.scenario_id,
            self.split_unit_id,
            self.policy_id,
            self.opponent_policy_id,
            self.policy_artifact_fingerprint,
            self.policy_configuration_fingerprint,
            self.opponent_artifact_fingerprint,
            self.opponent_configuration_fingerprint,
            self.randomization_group,
            self.deck_fingerprint,
            self.deck_profile_fingerprint,
            self.deck_definition_fingerprint,
            self.opponent_deck_fingerprint,
            self.opponent_deck_profile_fingerprint,
            self.opponent_deck_definition_fingerprint,
            self.trace_fingerprint,
            self.replay_fingerprint,
        )
        if any(not isinstance(value, str) or not value for value in strings):
            raise EvaluationValidationError(
                "evaluation game identity fields must be non-empty strings"
            )
        for name, value in (
            (
                "policy artifact fingerprint",
                self.policy_artifact_fingerprint,
            ),
            (
                "policy configuration fingerprint",
                self.policy_configuration_fingerprint,
            ),
            (
                "opponent artifact fingerprint",
                self.opponent_artifact_fingerprint,
            ),
            (
                "opponent configuration fingerprint",
                self.opponent_configuration_fingerprint,
            ),
            ("deck profile fingerprint", self.deck_profile_fingerprint),
            (
                "deck definition fingerprint",
                self.deck_definition_fingerprint,
            ),
            (
                "opponent deck profile fingerprint",
                self.opponent_deck_profile_fingerprint,
            ),
            (
                "opponent deck definition fingerprint",
                self.opponent_deck_definition_fingerprint,
            ),
            ("trace fingerprint", self.trace_fingerprint),
            ("replay fingerprint", self.replay_fingerprint),
        ):
            if _SHA256_PATTERN.fullmatch(value) is None:
                raise EvaluationValidationError(
                    f"{name} must be a lowercase SHA-256"
                )
        if self.policy_id == self.opponent_policy_id:
            raise EvaluationValidationError(
                "evaluated and opponent policies must be distinguishable"
            )
        if self.policy_seat not in (0, 1):
            raise EvaluationValidationError("policy seat must be zero or one")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise EvaluationValidationError("evaluation seed must be an int")
        if not isinstance(self.outcome, GameOutcome):
            raise EvaluationValidationError(
                "game outcome must be a GameOutcome"
            )
        counts = (
            self.decision_count,
            self.fallback_count,
            self.illegal_decisions,
            self.hard_oracle_decisions,
            self.hard_oracle_violations,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in counts
        ):
            raise EvaluationValidationError(
                "evaluation counters must be non-negative integers"
            )
        if self.fallback_count > self.decision_count:
            raise EvaluationValidationError(
                "fallback count cannot exceed decision count"
            )
        if (
            self.illegal_decisions > self.decision_count
            or self.hard_oracle_decisions > self.decision_count
            or self.hard_oracle_violations > self.hard_oracle_decisions
        ):
            raise EvaluationValidationError(
                "decision/violation counters are internally inconsistent"
            )

    def to_data(self) -> dict[str, Any]:
        return {
            "game_id": self.game_id,
            "scenario_id": self.scenario_id,
            "split_unit_id": self.split_unit_id,
            "policy_id": self.policy_id,
            "opponent_policy_id": self.opponent_policy_id,
            "policy_artifact_fingerprint": (
                self.policy_artifact_fingerprint
            ),
            "policy_configuration_fingerprint": (
                self.policy_configuration_fingerprint
            ),
            "opponent_artifact_fingerprint": (
                self.opponent_artifact_fingerprint
            ),
            "opponent_configuration_fingerprint": (
                self.opponent_configuration_fingerprint
            ),
            "policy_seat": self.policy_seat,
            "randomization_group": self.randomization_group,
            "seed": self.seed,
            "deck_fingerprint": self.deck_fingerprint,
            "deck_profile_fingerprint": self.deck_profile_fingerprint,
            "deck_definition_fingerprint": (
                self.deck_definition_fingerprint
            ),
            "opponent_deck_fingerprint": self.opponent_deck_fingerprint,
            "opponent_deck_profile_fingerprint": (
                self.opponent_deck_profile_fingerprint
            ),
            "opponent_deck_definition_fingerprint": (
                self.opponent_deck_definition_fingerprint
            ),
            "trace_fingerprint": self.trace_fingerprint,
            "replay_fingerprint": self.replay_fingerprint,
            "outcome": self.outcome.value,
            "decision_count": self.decision_count,
            "fallback_count": self.fallback_count,
            "illegal_decisions": self.illegal_decisions,
            "hard_oracle_decisions": self.hard_oracle_decisions,
            "hard_oracle_violations": self.hard_oracle_violations,
        }

    @classmethod
    def from_data(cls, raw: object) -> EvaluationGame:
        expected = {
            "game_id",
            "scenario_id",
            "split_unit_id",
            "policy_id",
            "opponent_policy_id",
            "policy_artifact_fingerprint",
            "policy_configuration_fingerprint",
            "opponent_artifact_fingerprint",
            "opponent_configuration_fingerprint",
            "policy_seat",
            "randomization_group",
            "seed",
            "deck_fingerprint",
            "deck_profile_fingerprint",
            "deck_definition_fingerprint",
            "opponent_deck_fingerprint",
            "opponent_deck_profile_fingerprint",
            "opponent_deck_definition_fingerprint",
            "trace_fingerprint",
            "replay_fingerprint",
            "outcome",
            "decision_count",
            "fallback_count",
            "illegal_decisions",
            "hard_oracle_decisions",
            "hard_oracle_violations",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise EvaluationValidationError(
                "evaluation game keys differ from schema"
            )
        values = dict(raw)
        values["outcome"] = GameOutcome(raw["outcome"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class PolicyEvaluationMetrics:
    policy_id: str
    policy_artifact_fingerprint: str
    policy_configuration_fingerprint: str
    opponent_policy_ids: tuple[str, ...]
    opponent_runtime_fingerprints: tuple[
        tuple[str, str, str], ...
    ]
    scenario_ids: tuple[str, ...]
    pair_count: int
    game_count: int
    wins: int
    draws: int
    losses: int
    score_rate: float
    utility_mean: float
    first_seat_score_rate: float
    second_seat_score_rate: float
    seat_score_gap: float
    fallback_rate: float
    illegal_decisions: int
    hard_oracle_decisions: int
    hard_oracle_violations: int
    evidence_fingerprint: str
    metrics_version: str = SEAT_BALANCED_METRICS_VERSION


@dataclass(frozen=True, kw_only=True)
class PairedPolicyComparison:
    candidate: PolicyEvaluationMetrics
    baseline: PolicyEvaluationMetrics
    scenario_score_deltas: tuple[tuple[str, float], ...]
    mean_score_delta: float
    delta_lower_confidence_bound: float
    delta_upper_confidence_bound: float
    confidence_level: float
    first_seat_delta: float
    second_seat_delta: float
    seat_delta_gap: float
    fallback_rate_increase: float
    comparison_fingerprint: str
    metrics_version: str = SEAT_BALANCED_METRICS_VERSION


def _ordered_games(
    games: Iterable[EvaluationGame],
) -> tuple[EvaluationGame, ...]:
    ordered = tuple(sorted(games, key=lambda game: game.game_id))
    if not ordered:
        raise EvaluationValidationError(
            "seat-balanced evaluation requires completed games"
        )
    if len({game.game_id for game in ordered}) != len(ordered):
        raise EvaluationValidationError("evaluation game IDs must be unique")
    if len({game.trace_fingerprint for game in ordered}) != len(ordered):
        raise EvaluationValidationError(
            "evaluation trace fingerprints must be unique"
        )
    if len({game.replay_fingerprint for game in ordered}) != len(ordered):
        raise EvaluationValidationError(
            "evaluation replay fingerprints must be unique"
        )
    return ordered


def _scenario_pairs(
    games: tuple[EvaluationGame, ...],
) -> dict[str, tuple[EvaluationGame, EvaluationGame]]:
    grouped: dict[str, list[EvaluationGame]] = {}
    for game in games:
        grouped.setdefault(game.scenario_id, []).append(game)
    result: dict[str, tuple[EvaluationGame, EvaluationGame]] = {}
    sampling_units: dict[tuple[object, ...], str] = {}
    randomization_groups: dict[str, str] = {}
    for scenario_id, members in grouped.items():
        if len(members) != 2 or {game.policy_seat for game in members} != {
            0,
            1,
        }:
            raise EvaluationValidationError(
                f"scenario {scenario_id!r} is not a complete two-seat pair"
            )
        first = next(game for game in members if game.policy_seat == 0)
        second = next(game for game in members if game.policy_seat == 1)
        invariants = (
            "split_unit_id",
            "policy_id",
            "opponent_policy_id",
            "policy_artifact_fingerprint",
            "policy_configuration_fingerprint",
            "opponent_artifact_fingerprint",
            "opponent_configuration_fingerprint",
            "randomization_group",
            "seed",
            "deck_fingerprint",
            "deck_profile_fingerprint",
            "deck_definition_fingerprint",
            "opponent_deck_fingerprint",
            "opponent_deck_profile_fingerprint",
            "opponent_deck_definition_fingerprint",
        )
        for name in invariants:
            if getattr(first, name) != getattr(second, name):
                raise EvaluationValidationError(
                    f"scenario {scenario_id!r} changes {name} across seats"
                )
        sampling_unit = (
            first.split_unit_id,
            first.opponent_policy_id,
            first.opponent_artifact_fingerprint,
            first.opponent_configuration_fingerprint,
            first.deck_fingerprint,
            first.deck_profile_fingerprint,
            first.deck_definition_fingerprint,
            first.opponent_deck_fingerprint,
            first.opponent_deck_profile_fingerprint,
            first.opponent_deck_definition_fingerprint,
            first.seed,
        )
        previous = sampling_units.setdefault(sampling_unit, scenario_id)
        if previous != scenario_id:
            raise EvaluationValidationError(
                f"scenarios {previous!r} and {scenario_id!r} duplicate "
                "one randomization/deck sampling unit"
            )
        previous = randomization_groups.setdefault(
            first.randomization_group, scenario_id
        )
        if previous != scenario_id:
            raise EvaluationValidationError(
                f"scenarios {previous!r} and {scenario_id!r} reuse one "
                "randomization group"
            )
        result[scenario_id] = (first, second)
    return result


def summarize_policy_evaluation(
    games: Iterable[EvaluationGame],
) -> PolicyEvaluationMetrics:
    """Summarize only complete, invariant two-seat match pairs."""

    ordered = _ordered_games(games)
    policy_ids = {game.policy_id for game in ordered}
    artifacts = {game.policy_artifact_fingerprint for game in ordered}
    configurations = {
        game.policy_configuration_fingerprint for game in ordered
    }
    if (
        len(policy_ids) != 1
        or len(artifacts) != 1
        or len(configurations) != 1
    ):
        raise EvaluationValidationError(
            "one policy summary cannot mix policy/artifact configurations"
        )
    pairs = _scenario_pairs(ordered)
    scores = tuple(game.outcome.score for game in ordered)
    utilities = tuple(game.outcome.utility for game in ordered)
    first_scores = tuple(pair[0].outcome.score for pair in pairs.values())
    second_scores = tuple(pair[1].outcome.score for pair in pairs.values())
    decision_count = sum(game.decision_count for game in ordered)
    fallback_count = sum(game.fallback_count for game in ordered)
    first_rate = sum(first_scores) / len(first_scores)
    second_rate = sum(second_scores) / len(second_scores)
    evidence_fingerprint = canonical_fingerprint(
        [game.to_data() for game in ordered]
    )
    return PolicyEvaluationMetrics(
        policy_id=next(iter(policy_ids)),
        policy_artifact_fingerprint=next(iter(artifacts)),
        policy_configuration_fingerprint=next(iter(configurations)),
        opponent_policy_ids=tuple(
            sorted({game.opponent_policy_id for game in ordered})
        ),
        opponent_runtime_fingerprints=tuple(
            sorted(
                {
                    (
                        game.opponent_policy_id,
                        game.opponent_artifact_fingerprint,
                        game.opponent_configuration_fingerprint,
                    )
                    for game in ordered
                }
            )
        ),
        scenario_ids=tuple(sorted(pairs)),
        pair_count=len(pairs),
        game_count=len(ordered),
        wins=sum(game.outcome is GameOutcome.WIN for game in ordered),
        draws=sum(game.outcome is GameOutcome.DRAW for game in ordered),
        losses=sum(game.outcome is GameOutcome.LOSS for game in ordered),
        score_rate=sum(scores) / len(scores),
        utility_mean=sum(utilities) / len(utilities),
        first_seat_score_rate=first_rate,
        second_seat_score_rate=second_rate,
        seat_score_gap=first_rate - second_rate,
        fallback_rate=(
            fallback_count / decision_count if decision_count else 0.0
        ),
        illegal_decisions=sum(game.illegal_decisions for game in ordered),
        hard_oracle_decisions=sum(
            game.hard_oracle_decisions for game in ordered
        ),
        hard_oracle_violations=sum(
            game.hard_oracle_violations for game in ordered
        ),
        evidence_fingerprint=evidence_fingerprint,
    )


def _assert_comparable_scenarios(
    candidate_pairs: dict[str, tuple[EvaluationGame, EvaluationGame]],
    baseline_pairs: dict[str, tuple[EvaluationGame, EvaluationGame]],
) -> None:
    if set(candidate_pairs) != set(baseline_pairs):
        raise EvaluationValidationError(
            "candidate and baseline scenario sets differ"
        )
    for scenario_id in candidate_pairs:
        candidate = candidate_pairs[scenario_id]
        baseline = baseline_pairs[scenario_id]
        for seat in (0, 1):
            candidate_game = candidate[seat]
            baseline_game = baseline[seat]
            invariants = (
                "scenario_id",
                "split_unit_id",
                "opponent_policy_id",
                "opponent_artifact_fingerprint",
                "opponent_configuration_fingerprint",
                "policy_seat",
                "randomization_group",
                "seed",
                "deck_fingerprint",
                "deck_profile_fingerprint",
                "deck_definition_fingerprint",
                "opponent_deck_fingerprint",
                "opponent_deck_profile_fingerprint",
                "opponent_deck_definition_fingerprint",
            )
            for name in invariants:
                if getattr(candidate_game, name) != getattr(
                    baseline_game, name
                ):
                    raise EvaluationValidationError(
                        f"candidate/baseline scenario {scenario_id!r} "
                        f"changes {name}"
                    )


def compare_policy_evaluations(
    candidate_games: Iterable[EvaluationGame],
    baseline_games: Iterable[EvaluationGame],
    *,
    confidence_level: float = 0.95,
) -> PairedPolicyComparison:
    """Compare policies on identical scenarios, seeds, decks, and both seats.

    The confidence interval is a deterministic Hoeffding bound over paired
    scenario score deltas in ``[-1, 1]``.  It is deliberately conservative and
    cannot turn a tiny or missing run into promotion evidence.
    """

    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not 0.0 < float(confidence_level) < 1.0
    ):
        raise EvaluationValidationError(
            "confidence level must be strictly between zero and one"
        )
    candidate_ordered = _ordered_games(candidate_games)
    baseline_ordered = _ordered_games(baseline_games)
    if {
        game.trace_fingerprint for game in candidate_ordered
    }.intersection(game.trace_fingerprint for game in baseline_ordered):
        raise EvaluationValidationError(
            "candidate and baseline cannot reuse evaluation traces"
        )
    if {
        game.replay_fingerprint for game in candidate_ordered
    }.intersection(game.replay_fingerprint for game in baseline_ordered):
        raise EvaluationValidationError(
            "candidate and baseline cannot reuse evaluation replays"
        )
    candidate_metrics = summarize_policy_evaluation(candidate_ordered)
    baseline_metrics = summarize_policy_evaluation(baseline_ordered)
    if candidate_metrics.policy_id == baseline_metrics.policy_id:
        raise EvaluationValidationError(
            "candidate and baseline policy IDs must differ"
        )
    candidate_pairs = _scenario_pairs(candidate_ordered)
    baseline_pairs = _scenario_pairs(baseline_ordered)
    _assert_comparable_scenarios(candidate_pairs, baseline_pairs)

    deltas: list[tuple[str, float]] = []
    for scenario_id in sorted(candidate_pairs):
        candidate_score = sum(
            game.outcome.score for game in candidate_pairs[scenario_id]
        ) / 2.0
        baseline_score = sum(
            game.outcome.score for game in baseline_pairs[scenario_id]
        ) / 2.0
        deltas.append((scenario_id, candidate_score - baseline_score))
    mean_delta = sum(value for _, value in deltas) / len(deltas)
    alpha = 1.0 - float(confidence_level)
    radius = 2.0 * math.sqrt(
        math.log(2.0 / alpha) / (2.0 * len(deltas))
    )
    lower = max(-1.0, mean_delta - radius)
    upper = min(1.0, mean_delta + radius)
    first_delta = (
        candidate_metrics.first_seat_score_rate
        - baseline_metrics.first_seat_score_rate
    )
    second_delta = (
        candidate_metrics.second_seat_score_rate
        - baseline_metrics.second_seat_score_rate
    )
    fingerprint_payload = {
        "metrics_version": SEAT_BALANCED_METRICS_VERSION,
        "candidate_evidence": candidate_metrics.evidence_fingerprint,
        "baseline_evidence": baseline_metrics.evidence_fingerprint,
        "scenario_score_deltas": deltas,
        "confidence_level": float(confidence_level),
    }
    return PairedPolicyComparison(
        candidate=candidate_metrics,
        baseline=baseline_metrics,
        scenario_score_deltas=tuple(deltas),
        mean_score_delta=mean_delta,
        delta_lower_confidence_bound=lower,
        delta_upper_confidence_bound=upper,
        confidence_level=float(confidence_level),
        first_seat_delta=first_delta,
        second_seat_delta=second_delta,
        seat_delta_gap=first_delta - second_delta,
        fallback_rate_increase=(
            candidate_metrics.fallback_rate - baseline_metrics.fallback_rate
        ),
        comparison_fingerprint=canonical_fingerprint(fingerprint_payload),
    )


__all__ = [
    "SEAT_BALANCED_METRICS_VERSION",
    "EvaluationGame",
    "EvaluationValidationError",
    "GameOutcome",
    "PairedPolicyComparison",
    "PolicyEvaluationMetrics",
    "compare_policy_evaluations",
    "summarize_policy_evaluation",
]
