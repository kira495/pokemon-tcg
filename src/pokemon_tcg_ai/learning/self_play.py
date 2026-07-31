"""Deterministic, seat-balanced self-play scheduling hooks.

This module only describes work and records immutable results.  It does not
launch processes, select decks by name, or claim that scheduled games ran.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping

from .contracts import (
    LearningContractError,
    canonical_fingerprint,
    canonical_json,
)
from .metrics import GameOutcome


SELF_PLAY_MANIFEST_VERSION = "self-play-manifest.v2"
SELF_PLAY_RESULT_VERSION = "self-play-result.v2"


class SelfPlayValidationError(LearningContractError):
    """Raised when a self-play population, schedule, or result is invalid."""


class PopulationRole(str, Enum):
    CURRENT = "current"
    HISTORICAL = "historical"
    HEURISTIC = "heuristic"
    VARIED_STRENGTH = "varied_strength"


class SelfPlayResultStatus(str, Enum):
    COMPLETED = "completed"
    FAULT = "fault"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


@dataclass(frozen=True, kw_only=True)
class SelfPlayPolicy:
    policy_id: str
    population_role: PopulationRole
    implementation_version: str
    artifact_fingerprint: str = ""
    configuration_fingerprint: str = ""

    def __post_init__(self) -> None:
        if (
            not self.policy_id
            or not self.implementation_version
            or not isinstance(self.population_role, PopulationRole)
        ):
            raise SelfPlayValidationError(
                "self-play policy identity, role, and version are required"
            )
        if any(
            not isinstance(value, str)
            for value in (
                self.policy_id,
                self.implementation_version,
                self.artifact_fingerprint,
                self.configuration_fingerprint,
            )
        ):
            raise SelfPlayValidationError(
                "self-play policy runtime fields must be strings"
            )

    def to_data(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "population_role": self.population_role.value,
            "implementation_version": self.implementation_version,
            "artifact_fingerprint": self.artifact_fingerprint,
            "configuration_fingerprint": self.configuration_fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> SelfPlayPolicy:
        if not isinstance(raw, Mapping) or set(raw) != {
            "policy_id",
            "population_role",
            "implementation_version",
            "artifact_fingerprint",
            "configuration_fingerprint",
        }:
            raise SelfPlayValidationError(
                "self-play policy keys differ from schema"
            )
        return cls(
            policy_id=raw["policy_id"],
            population_role=PopulationRole(raw["population_role"]),
            implementation_version=raw["implementation_version"],
            artifact_fingerprint=raw["artifact_fingerprint"],
            configuration_fingerprint=raw[
                "configuration_fingerprint"
            ],
        )


@dataclass(frozen=True, kw_only=True)
class SelfPlayDeck:
    deck_fingerprint: str
    profile_fingerprint: str
    source_fingerprint: str

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value
            for value in (
                self.deck_fingerprint,
                self.profile_fingerprint,
                self.source_fingerprint,
            )
        ):
            raise SelfPlayValidationError(
                "self-play deck fingerprints are required"
            )

    def to_data(self) -> dict[str, Any]:
        return {
            "deck_fingerprint": self.deck_fingerprint,
            "profile_fingerprint": self.profile_fingerprint,
            "source_fingerprint": self.source_fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> SelfPlayDeck:
        if not isinstance(raw, Mapping) or set(raw) != {
            "deck_fingerprint",
            "profile_fingerprint",
            "source_fingerprint",
        }:
            raise SelfPlayValidationError(
                "self-play deck keys differ from schema"
            )
        return cls(
            deck_fingerprint=raw["deck_fingerprint"],
            profile_fingerprint=raw["profile_fingerprint"],
            source_fingerprint=raw["source_fingerprint"],
        )


@dataclass(frozen=True, kw_only=True)
class SelfPlayJob:
    job_id: str
    pairing_id: str
    policy_a_id: str
    policy_b_id: str
    policy_a_deck_fingerprint: str
    policy_b_deck_fingerprint: str
    policy_a_seat: int
    base_seed: int
    seed: int
    repeat_index: int
    trace_output_key: str

    def __post_init__(self) -> None:
        strings = (
            self.job_id,
            self.pairing_id,
            self.policy_a_id,
            self.policy_b_id,
            self.policy_a_deck_fingerprint,
            self.policy_b_deck_fingerprint,
            self.trace_output_key,
        )
        if any(not isinstance(value, str) or not value for value in strings):
            raise SelfPlayValidationError(
                "self-play job identity fields must not be empty"
            )
        if self.policy_a_id == self.policy_b_id:
            raise SelfPlayValidationError(
                "self-play jobs require distinguishable policy checkpoints"
            )
        if self.policy_a_seat not in (0, 1):
            raise SelfPlayValidationError(
                "policy A seat must be zero or one"
            )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or isinstance(self.base_seed, bool)
            or not isinstance(self.base_seed, int)
            or isinstance(self.repeat_index, bool)
            or not isinstance(self.repeat_index, int)
            or self.repeat_index < 0
        ):
            raise SelfPlayValidationError(
                "self-play seed/repeat index must be valid integers"
            )

    def to_data(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "pairing_id": self.pairing_id,
            "policy_a_id": self.policy_a_id,
            "policy_b_id": self.policy_b_id,
            "policy_a_deck_fingerprint": (
                self.policy_a_deck_fingerprint
            ),
            "policy_b_deck_fingerprint": (
                self.policy_b_deck_fingerprint
            ),
            "policy_a_seat": self.policy_a_seat,
            "base_seed": self.base_seed,
            "seed": self.seed,
            "repeat_index": self.repeat_index,
            "trace_output_key": self.trace_output_key,
        }

    @classmethod
    def from_data(cls, raw: object) -> SelfPlayJob:
        expected = {
            "job_id",
            "pairing_id",
            "policy_a_id",
            "policy_b_id",
            "policy_a_deck_fingerprint",
            "policy_b_deck_fingerprint",
            "policy_a_seat",
            "base_seed",
            "seed",
            "repeat_index",
            "trace_output_key",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise SelfPlayValidationError(
                "self-play job keys differ from schema"
            )
        return cls(**raw)


@dataclass(frozen=True, kw_only=True)
class SelfPlayManifest:
    policies: tuple[SelfPlayPolicy, ...]
    decks: tuple[SelfPlayDeck, ...]
    jobs: tuple[SelfPlayJob, ...]
    base_seeds: tuple[int, ...]
    repeats: int
    require_diverse_population: bool
    schedule_seed: str
    manifest_version: str = SELF_PLAY_MANIFEST_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.manifest_version != SELF_PLAY_MANIFEST_VERSION:
            raise SelfPlayValidationError(
                "unsupported self-play manifest version"
            )
        policies = tuple(
            sorted(self.policies, key=lambda item: item.policy_id)
        )
        decks = tuple(
            sorted(self.decks, key=lambda item: item.deck_fingerprint)
        )
        jobs = tuple(sorted(self.jobs, key=lambda item: item.job_id))
        base_seeds = tuple(sorted(set(self.base_seeds)))
        if (
            len(policies) < 2
            or not decks
            or not jobs
            or len({item.policy_id for item in policies}) != len(policies)
            or len({item.deck_fingerprint for item in decks}) != len(decks)
            or len({item.job_id for item in jobs}) != len(jobs)
        ):
            raise SelfPlayValidationError(
                "self-play manifest requires unique policies, decks, and jobs"
            )
        if (
            not base_seeds
            or any(
                isinstance(seed, bool) or not isinstance(seed, int)
                for seed in base_seeds
            )
            or isinstance(self.repeats, bool)
            or not isinstance(self.repeats, int)
            or self.repeats <= 0
            or not isinstance(self.require_diverse_population, bool)
        ):
            raise SelfPlayValidationError(
                "self-play manifest schedule parameters are invalid"
            )
        policy_ids = {item.policy_id for item in policies}
        deck_ids = {item.deck_fingerprint for item in decks}
        runtime_fingerprints = {
            canonical_fingerprint(
                {
                    "implementation_version": policy.implementation_version,
                    "artifact_fingerprint": policy.artifact_fingerprint,
                    "configuration_fingerprint": (
                        policy.configuration_fingerprint
                    ),
                }
            )
            for policy in policies
        }
        if len(runtime_fingerprints) != len(policies):
            raise SelfPlayValidationError(
                "self-play population contains duplicate policy runtimes"
            )
        if self.require_diverse_population:
            required_roles = {
                PopulationRole.CURRENT,
                PopulationRole.HISTORICAL,
                PopulationRole.HEURISTIC,
                PopulationRole.VARIED_STRENGTH,
            }
            roles = {policy.population_role for policy in policies}
            if not required_roles.issubset(roles):
                raise SelfPlayValidationError(
                    "self-play manifest lacks a diverse policy population"
                )
        grouped: dict[str, list[SelfPlayJob]] = {}
        trace_output_keys: set[str] = set()
        schedule_coordinates: set[tuple[object, ...]] = set()
        for job in jobs:
            if {job.policy_a_id, job.policy_b_id}.difference(policy_ids):
                raise SelfPlayValidationError(
                    "self-play job references an unknown policy"
                )
            if {
                job.policy_a_deck_fingerprint,
                job.policy_b_deck_fingerprint,
            }.difference(deck_ids):
                raise SelfPlayValidationError(
                    "self-play job references an unknown deck"
                )
            if job.trace_output_key in trace_output_keys:
                raise SelfPlayValidationError(
                    "self-play trace output keys must be unique"
                )
            trace_output_keys.add(job.trace_output_key)
            coordinate = (
                job.policy_a_id,
                job.policy_b_id,
                job.policy_a_deck_fingerprint,
                job.policy_b_deck_fingerprint,
                job.policy_a_seat,
                job.seed,
                job.repeat_index,
            )
            if coordinate in schedule_coordinates:
                raise SelfPlayValidationError(
                    "self-play schedule coordinates must be unique"
                )
            schedule_coordinates.add(coordinate)
            grouped.setdefault(job.pairing_id, []).append(job)
        for pairing_id, members in grouped.items():
            if len(members) != 2 or {
                member.policy_a_seat for member in members
            } != {0, 1}:
                raise SelfPlayValidationError(
                    f"pairing {pairing_id!r} is not seat-balanced"
                )
            first, second = sorted(
                members, key=lambda item: item.policy_a_seat
            )
            invariants = (
                "policy_a_id",
                "policy_b_id",
                "policy_a_deck_fingerprint",
                "policy_b_deck_fingerprint",
                "seed",
                "base_seed",
                "repeat_index",
            )
            if any(
                getattr(first, name) != getattr(second, name)
                for name in invariants
            ):
                raise SelfPlayValidationError(
                    f"pairing {pairing_id!r} changes configuration by seat"
                )
        job_by_id = {job.job_id: job for job in jobs}
        expected_job_ids: set[str] = set()
        for first_index, policy_a in enumerate(policies):
            for policy_b in policies[first_index + 1 :]:
                for deck_a in decks:
                    for deck_b in decks:
                        for base_seed in base_seeds:
                            for repeat_index in range(self.repeats):
                                payload = {
                                    "schedule_seed": self.schedule_seed,
                                    "policy_a": policy_a.to_data(),
                                    "policy_b": policy_b.to_data(),
                                    "deck_a": deck_a.to_data(),
                                    "deck_b": deck_b.to_data(),
                                    "base_seed": base_seed,
                                    "repeat_index": repeat_index,
                                }
                                pairing_id = canonical_fingerprint(payload)
                                effective_seed = int(
                                    canonical_fingerprint(
                                        {
                                            "self_play_effective_seed": (
                                                payload
                                            )
                                        }
                                    )[:16],
                                    16,
                                )
                                for seat in (0, 1):
                                    job_id = canonical_fingerprint(
                                        {
                                            **payload,
                                            "policy_a_seat": seat,
                                        }
                                    )
                                    expected_job_ids.add(job_id)
                                    matching = job_by_id.get(job_id)
                                    expected_job = SelfPlayJob(
                                        job_id=job_id,
                                        pairing_id=pairing_id,
                                        policy_a_id=policy_a.policy_id,
                                        policy_b_id=policy_b.policy_id,
                                        policy_a_deck_fingerprint=(
                                            deck_a.deck_fingerprint
                                        ),
                                        policy_b_deck_fingerprint=(
                                            deck_b.deck_fingerprint
                                        ),
                                        policy_a_seat=seat,
                                        base_seed=base_seed,
                                        seed=effective_seed,
                                        repeat_index=repeat_index,
                                        trace_output_key=(
                                            f"self-play/{pairing_id}/{seat}"
                                        ),
                                    )
                                    if matching != expected_job:
                                        raise SelfPlayValidationError(
                                            "self-play manifest differs from "
                                            "its declared complete schedule"
                                        )
        if expected_job_ids != {job.job_id for job in jobs}:
            raise SelfPlayValidationError(
                "self-play manifest omits or adds schedule jobs"
            )
        object.__setattr__(self, "policies", policies)
        object.__setattr__(self, "decks", decks)
        object.__setattr__(self, "jobs", jobs)
        object.__setattr__(self, "base_seeds", base_seeds)
        expected = canonical_fingerprint(self.fingerprint_payload())
        if self.fingerprint and self.fingerprint != expected:
            raise SelfPlayValidationError(
                "self-play manifest fingerprint mismatch"
            )
        object.__setattr__(self, "fingerprint", expected)

    @property
    def population_roles(self) -> frozenset[PopulationRole]:
        return frozenset(policy.population_role for policy in self.policies)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "schedule_seed": self.schedule_seed,
            "base_seeds": list(self.base_seeds),
            "repeats": self.repeats,
            "require_diverse_population": (
                self.require_diverse_population
            ),
            "policies": [policy.to_data() for policy in self.policies],
            "decks": [deck.to_data() for deck in self.decks],
            "jobs": [job.to_data() for job in self.jobs],
        }

    def to_data(self) -> dict[str, Any]:
        return {
            **self.fingerprint_payload(),
            "fingerprint": self.fingerprint,
        }

    def to_json(self) -> str:
        return canonical_json(self.to_data())

    @classmethod
    def from_data(cls, raw: object) -> SelfPlayManifest:
        expected = {
            "manifest_version",
            "schedule_seed",
            "base_seeds",
            "repeats",
            "require_diverse_population",
            "policies",
            "decks",
            "jobs",
            "fingerprint",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise SelfPlayValidationError(
                "self-play manifest keys differ from schema"
            )
        if any(
            not isinstance(raw[field], list)
            for field in ("policies", "decks", "jobs", "base_seeds")
        ):
            raise SelfPlayValidationError(
                "self-play manifest collections must be lists"
            )
        return cls(
            manifest_version=raw["manifest_version"],
            schedule_seed=raw["schedule_seed"],
            base_seeds=tuple(raw["base_seeds"]),
            repeats=raw["repeats"],
            require_diverse_population=raw[
                "require_diverse_population"
            ],
            policies=tuple(
                SelfPlayPolicy.from_data(item) for item in raw["policies"]
            ),
            decks=tuple(
                SelfPlayDeck.from_data(item) for item in raw["decks"]
            ),
            jobs=tuple(SelfPlayJob.from_data(item) for item in raw["jobs"]),
            fingerprint=raw["fingerprint"],
        )


@dataclass(frozen=True, kw_only=True)
class SelfPlayJobResult:
    job_id: str
    manifest_fingerprint: str
    status: SelfPlayResultStatus
    trace_fingerprint: str
    replay_fingerprint: str
    winner_seat: int | None
    decision_counts: tuple[int, int]
    fallback_counts: tuple[int, int]
    attempt_index: int = 0
    attempt_id: str = ""
    illegal_decisions: tuple[int, int] = (0, 0)
    hard_oracle_decisions: tuple[int, int] = (0, 0)
    hard_oracle_violations: tuple[int, int] = (0, 0)
    result_version: str = SELF_PLAY_RESULT_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.result_version != SELF_PLAY_RESULT_VERSION:
            raise SelfPlayValidationError(
                "unsupported self-play result version"
            )
        if (
            not self.job_id
            or not self.manifest_fingerprint
            or not isinstance(self.status, SelfPlayResultStatus)
        ):
            raise SelfPlayValidationError(
                "self-play result identity and status are required"
            )
        if (
            isinstance(self.attempt_index, bool)
            or not isinstance(self.attempt_index, int)
            or self.attempt_index < 0
        ):
            raise SelfPlayValidationError(
                "self-play attempt index must be a non-negative integer"
            )
        expected_attempt_id = canonical_fingerprint(
            {
                "job_id": self.job_id,
                "attempt_index": self.attempt_index,
            }
        )
        if self.attempt_id and self.attempt_id != expected_attempt_id:
            raise SelfPlayValidationError(
                "self-play attempt ID differs from its job/index"
            )
        object.__setattr__(self, "attempt_id", expected_attempt_id)
        for value in (
            self.manifest_fingerprint,
            self.trace_fingerprint,
            self.replay_fingerprint,
        ):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise SelfPlayValidationError(
                    "self-play result fingerprints must be SHA-256 values"
                )
        if self.winner_seat not in (None, 0, 1):
            raise SelfPlayValidationError(
                "winner seat must be zero, one, or null for a draw"
            )
        if (
            self.status is not SelfPlayResultStatus.COMPLETED
            and self.winner_seat is not None
        ):
            raise SelfPlayValidationError(
                "non-completed self-play attempts cannot report a winner"
            )
        for field_name in (
            "decision_counts",
            "fallback_counts",
            "illegal_decisions",
            "hard_oracle_decisions",
            "hard_oracle_violations",
        ):
            values = getattr(self, field_name)
            if (
                not isinstance(values, tuple)
                or len(values) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    for value in values
                )
            ):
                raise SelfPlayValidationError(
                    f"{field_name} must be two non-negative integers"
                )
        if any(
            fallback > decisions
            for fallback, decisions in zip(
                self.fallback_counts, self.decision_counts, strict=True
            )
        ):
            raise SelfPlayValidationError(
                "result fallback count exceeds decision count"
            )
        if any(
            illegal > decisions
            or oracle > decisions
            or violations > oracle
            for illegal, oracle, violations, decisions in zip(
                self.illegal_decisions,
                self.hard_oracle_decisions,
                self.hard_oracle_violations,
                self.decision_counts,
                strict=True,
            )
        ):
            raise SelfPlayValidationError(
                "self-play decision/violation counters are inconsistent"
            )
        expected = canonical_fingerprint(self.fingerprint_payload())
        if self.fingerprint and self.fingerprint != expected:
            raise SelfPlayValidationError(
                "self-play result fingerprint mismatch"
            )
        object.__setattr__(self, "fingerprint", expected)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "result_version": self.result_version,
            "job_id": self.job_id,
            "manifest_fingerprint": self.manifest_fingerprint,
            "status": self.status.value,
            "attempt_index": self.attempt_index,
            "attempt_id": self.attempt_id,
            "trace_fingerprint": self.trace_fingerprint,
            "replay_fingerprint": self.replay_fingerprint,
            "winner_seat": self.winner_seat,
            "decision_counts": list(self.decision_counts),
            "fallback_counts": list(self.fallback_counts),
            "illegal_decisions": list(self.illegal_decisions),
            "hard_oracle_decisions": list(
                self.hard_oracle_decisions
            ),
            "hard_oracle_violations": list(
                self.hard_oracle_violations
            ),
        }

    def to_data(self) -> dict[str, Any]:
        return {
            **self.fingerprint_payload(),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> SelfPlayJobResult:
        expected = {
            "result_version",
            "job_id",
            "manifest_fingerprint",
            "status",
            "attempt_index",
            "attempt_id",
            "trace_fingerprint",
            "replay_fingerprint",
            "winner_seat",
            "decision_counts",
            "fallback_counts",
            "illegal_decisions",
            "hard_oracle_decisions",
            "hard_oracle_violations",
            "fingerprint",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise SelfPlayValidationError(
                "self-play result keys differ from schema"
            )
        tuple_fields = (
            "decision_counts",
            "fallback_counts",
            "illegal_decisions",
            "hard_oracle_decisions",
            "hard_oracle_violations",
        )
        if any(not isinstance(raw[name], list) for name in tuple_fields):
            raise SelfPlayValidationError(
                "self-play result counters must be lists"
            )
        return cls(
            result_version=raw["result_version"],
            job_id=raw["job_id"],
            manifest_fingerprint=raw["manifest_fingerprint"],
            status=SelfPlayResultStatus(raw["status"]),
            attempt_index=raw["attempt_index"],
            attempt_id=raw["attempt_id"],
            trace_fingerprint=raw["trace_fingerprint"],
            replay_fingerprint=raw["replay_fingerprint"],
            winner_seat=raw["winner_seat"],
            decision_counts=tuple(raw["decision_counts"]),
            fallback_counts=tuple(raw["fallback_counts"]),
            illegal_decisions=tuple(raw["illegal_decisions"]),
            hard_oracle_decisions=tuple(
                raw["hard_oracle_decisions"]
            ),
            hard_oracle_violations=tuple(
                raw["hard_oracle_violations"]
            ),
            fingerprint=raw["fingerprint"],
        )

    def outcome_for_seat(self, seat: int) -> GameOutcome:
        if seat not in (0, 1):
            raise SelfPlayValidationError("seat must be zero or one")
        if self.status is not SelfPlayResultStatus.COMPLETED:
            raise SelfPlayValidationError(
                "only completed jobs have a game outcome"
            )
        if self.winner_seat is None:
            return GameOutcome.DRAW
        return (
            GameOutcome.WIN
            if self.winner_seat == seat
            else GameOutcome.LOSS
        )


def build_self_play_manifest(
    *,
    policies: Iterable[SelfPlayPolicy],
    decks: Iterable[SelfPlayDeck],
    seeds: Iterable[int],
    repeats: int = 1,
    schedule_seed: str = "",
    require_diverse_population: bool = True,
) -> SelfPlayManifest:
    """Create a deterministic all-pairs, all-decks, both-seats schedule."""

    ordered_policies = tuple(
        sorted(policies, key=lambda item: item.policy_id)
    )
    ordered_decks = tuple(
        sorted(decks, key=lambda item: item.deck_fingerprint)
    )
    raw_seeds = tuple(seeds)
    if any(
        isinstance(seed, bool) or not isinstance(seed, int)
        for seed in raw_seeds
    ):
        raise SelfPlayValidationError("self-play seeds must be integers")
    ordered_seeds = tuple(sorted(set(raw_seeds)))
    if len(ordered_policies) < 2 or not ordered_decks or not ordered_seeds:
        raise SelfPlayValidationError(
            "self-play scheduling needs two policies, decks, and seeds"
        )
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise SelfPlayValidationError("self-play repeats must be positive")
    roles = {policy.population_role for policy in ordered_policies}
    required_roles = {
        PopulationRole.CURRENT,
        PopulationRole.HISTORICAL,
        PopulationRole.HEURISTIC,
        PopulationRole.VARIED_STRENGTH,
    }
    if require_diverse_population and not required_roles.issubset(roles):
        missing = ", ".join(
            sorted(role.value for role in required_roles.difference(roles))
        )
        raise SelfPlayValidationError(
            f"self-play population is missing required roles: {missing}"
        )

    jobs: list[SelfPlayJob] = []
    for first_index, policy_a in enumerate(ordered_policies):
        for policy_b in ordered_policies[first_index + 1 :]:
            for deck_a in ordered_decks:
                for deck_b in ordered_decks:
                    for seed in ordered_seeds:
                        for repeat_index in range(repeats):
                            pairing_payload = {
                                "schedule_seed": schedule_seed,
                                "policy_a": policy_a.to_data(),
                                "policy_b": policy_b.to_data(),
                                "deck_a": deck_a.to_data(),
                                "deck_b": deck_b.to_data(),
                                "base_seed": seed,
                                "repeat_index": repeat_index,
                            }
                            effective_seed = int(
                                canonical_fingerprint(
                                    {
                                        "self_play_effective_seed": (
                                            pairing_payload
                                        )
                                    }
                                )[:16],
                                16,
                            )
                            pairing_id = canonical_fingerprint(
                                pairing_payload
                            )
                            for seat in (0, 1):
                                job_id = canonical_fingerprint(
                                    {
                                        **pairing_payload,
                                        "policy_a_seat": seat,
                                    }
                                )
                                jobs.append(
                                    SelfPlayJob(
                                        job_id=job_id,
                                        pairing_id=pairing_id,
                                        policy_a_id=policy_a.policy_id,
                                        policy_b_id=policy_b.policy_id,
                                        policy_a_deck_fingerprint=(
                                            deck_a.deck_fingerprint
                                        ),
                                        policy_b_deck_fingerprint=(
                                            deck_b.deck_fingerprint
                                        ),
                                        policy_a_seat=seat,
                                        base_seed=seed,
                                        seed=effective_seed,
                                        repeat_index=repeat_index,
                                        trace_output_key=(
                                            f"self-play/{pairing_id}/{seat}"
                                        ),
                                    )
                                )
    return SelfPlayManifest(
        policies=ordered_policies,
        decks=ordered_decks,
        jobs=tuple(jobs),
        base_seeds=ordered_seeds,
        repeats=repeats,
        require_diverse_population=require_diverse_population,
        schedule_seed=schedule_seed,
    )


def pending_self_play_jobs(
    manifest: SelfPlayManifest,
    completed_results: Iterable[SelfPlayJobResult],
) -> tuple[SelfPlayJob, ...]:
    """Return remaining jobs after strictly validating completed result IDs."""

    completed = tuple(completed_results)
    known_ids = {job.job_id for job in manifest.jobs}
    reported_attempts: set[tuple[str, int]] = set()
    attempt_ids: set[str] = set()
    completed_ids: set[str] = set()
    trace_fingerprints: set[str] = set()
    replay_fingerprints: set[str] = set()
    for result in completed:
        if result.manifest_fingerprint != manifest.fingerprint:
            raise SelfPlayValidationError(
                "self-play result belongs to a different manifest"
            )
        if result.job_id not in known_ids:
            raise SelfPlayValidationError(
                "self-play result references an unknown job"
            )
        attempt = (result.job_id, result.attempt_index)
        if attempt in reported_attempts or result.attempt_id in attempt_ids:
            raise SelfPlayValidationError(
                "duplicate self-play job attempt result"
            )
        if (
            result.trace_fingerprint in trace_fingerprints
            or result.replay_fingerprint in replay_fingerprints
        ):
            raise SelfPlayValidationError(
                "self-play attempts must have unique traces and replays"
            )
        reported_attempts.add(attempt)
        attempt_ids.add(result.attempt_id)
        trace_fingerprints.add(result.trace_fingerprint)
        replay_fingerprints.add(result.replay_fingerprint)
        if result.status is SelfPlayResultStatus.COMPLETED:
            if result.job_id in completed_ids:
                raise SelfPlayValidationError(
                    "a self-play job cannot have multiple completed attempts"
                )
            completed_ids.add(result.job_id)
    return tuple(
        job for job in manifest.jobs if job.job_id not in completed_ids
    )


__all__ = [
    "SELF_PLAY_MANIFEST_VERSION",
    "SELF_PLAY_RESULT_VERSION",
    "PopulationRole",
    "SelfPlayDeck",
    "SelfPlayJob",
    "SelfPlayJobResult",
    "SelfPlayManifest",
    "SelfPlayPolicy",
    "SelfPlayResultStatus",
    "SelfPlayValidationError",
    "build_self_play_manifest",
    "pending_self_play_jobs",
]
