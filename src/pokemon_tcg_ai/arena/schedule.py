"""Deterministic round-robin match scheduling with strict resume.

The schedule builder mirrors the manifest discipline of
``learning/self_play.py`` (canonical-fingerprint identities, both-seats
legs, strict resume validation) but deliberately diverges where tournament
semantics differ from self-play-league semantics: mirror matches are allowed
(they are the clean seat-advantage baseline), each policy brings its own
deck instead of a deck cross-product, and no population-role coverage is
imposed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pokemon_tcg_ai.learning.contracts import canonical_fingerprint

ARENA_MANIFEST_VERSION = "arena-manifest.v1"

DECK_PLANS = ("default", "default_plus_swap")
MATCH_CONDITIONS = ("default_decks", "swapped_decks", "cross_deck")
_DECK_SIZE = 60
_SHA256_HEX_LENGTH = 64


class ArenaValidationError(ValueError):
    """Raised when arena scheduling or resume data violates its contract."""


def deck_fingerprint(deck: Sequence[int]) -> str:
    """Match the paired-battle harness deck fingerprint byte-for-byte."""

    payload = ",".join(str(card_id) for card_id in deck).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _require_sha256(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_HEX_LENGTH
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ArenaValidationError(
            f"{field_name} must be a lowercase sha256 hex digest"
        )
    return value


def _require_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ArenaValidationError(f"{field_name} must be an integer")
    return value


@dataclass(frozen=True, kw_only=True)
class ArenaPolicy:
    """One tournament participant: a registered policy key plus its deck."""

    policy_key: str
    deck_path: str
    deck_card_ids: tuple[int, ...]
    deck_fingerprint: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.policy_key, str) or not self.policy_key:
            raise ArenaValidationError("policy_key must be non-empty")
        if not isinstance(self.deck_path, str) or not self.deck_path:
            raise ArenaValidationError("deck_path must be non-empty")
        cards = tuple(
            _require_int(card_id, "deck card id")
            for card_id in self.deck_card_ids
        )
        if len(cards) != _DECK_SIZE:
            raise ArenaValidationError(
                f"deck must contain exactly {_DECK_SIZE} cards, "
                f"got {len(cards)}"
            )
        object.__setattr__(self, "deck_card_ids", cards)
        expected = deck_fingerprint(cards)
        if self.deck_fingerprint == "":
            object.__setattr__(self, "deck_fingerprint", expected)
        elif self.deck_fingerprint != expected:
            raise ArenaValidationError(
                f"deck_fingerprint does not match deck contents for "
                f"policy {self.policy_key!r}"
            )

    def to_data(self) -> dict[str, Any]:
        return {
            "policy_key": self.policy_key,
            "deck_path": self.deck_path,
            "deck_card_ids": list(self.deck_card_ids),
            "deck_fingerprint": self.deck_fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> ArenaPolicy:
        if not isinstance(raw, Mapping) or set(raw) != {
            "policy_key",
            "deck_path",
            "deck_card_ids",
            "deck_fingerprint",
        }:
            raise ArenaValidationError(
                "arena policy keys differ from the versioned schema"
            )
        return cls(
            policy_key=raw["policy_key"],
            deck_path=raw["deck_path"],
            deck_card_ids=tuple(raw["deck_card_ids"]),
            deck_fingerprint=raw["deck_fingerprint"],
        )


@dataclass(frozen=True, kw_only=True)
class MatchJob:
    """One scheduled game.  Two jobs per seat-swapped pair share a pair_id."""

    job_id: str
    pairing_id: str
    pair_id: str
    condition: str
    policy_a_key: str
    policy_b_key: str
    deck_a_path: str
    deck_a_fingerprint: str
    deck_b_path: str
    deck_b_fingerprint: str
    policy_a_seat: int
    base_seed: int
    policy_seed: int
    pair_index: int
    episode_step_limit: int

    def __post_init__(self) -> None:
        for name in ("job_id", "pairing_id", "pair_id"):
            _require_sha256(getattr(self, name), name)
        if self.condition not in MATCH_CONDITIONS:
            raise ArenaValidationError(
                f"unknown match condition {self.condition!r}"
            )
        for name in ("policy_a_key", "policy_b_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ArenaValidationError(f"{name} must be non-empty")
        for name in ("deck_a_fingerprint", "deck_b_fingerprint"):
            _require_sha256(getattr(self, name), name)
        if self.policy_a_seat not in (0, 1):
            raise ArenaValidationError("policy_a_seat must be zero or one")
        _require_int(self.base_seed, "base_seed")
        _require_int(self.policy_seed, "policy_seed")
        if _require_int(self.pair_index, "pair_index") < 0:
            raise ArenaValidationError("pair_index must be non-negative")
        if _require_int(self.episode_step_limit, "episode_step_limit") <= 0:
            raise ArenaValidationError("episode_step_limit must be positive")

    @property
    def policy_b_seat(self) -> int:
        return 1 - self.policy_a_seat

    def to_data(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "pairing_id": self.pairing_id,
            "pair_id": self.pair_id,
            "condition": self.condition,
            "policy_a_key": self.policy_a_key,
            "policy_b_key": self.policy_b_key,
            "deck_a_path": self.deck_a_path,
            "deck_a_fingerprint": self.deck_a_fingerprint,
            "deck_b_path": self.deck_b_path,
            "deck_b_fingerprint": self.deck_b_fingerprint,
            "policy_a_seat": self.policy_a_seat,
            "base_seed": self.base_seed,
            "policy_seed": self.policy_seed,
            "pair_index": self.pair_index,
            "episode_step_limit": self.episode_step_limit,
        }

    @classmethod
    def from_data(cls, raw: object) -> MatchJob:
        if not isinstance(raw, Mapping):
            raise ArenaValidationError("match job must be an object")
        expected = {
            "job_id",
            "pairing_id",
            "pair_id",
            "condition",
            "policy_a_key",
            "policy_b_key",
            "deck_a_path",
            "deck_a_fingerprint",
            "deck_b_path",
            "deck_b_fingerprint",
            "policy_a_seat",
            "base_seed",
            "policy_seed",
            "pair_index",
            "episode_step_limit",
        }
        if set(raw) != expected:
            raise ArenaValidationError(
                "match job keys differ from the versioned schema"
            )
        return cls(**{name: raw[name] for name in expected})


@dataclass(frozen=True, kw_only=True)
class ArenaManifest:
    """A complete, self-fingerprinting tournament schedule."""

    tournament_id: str
    policies: tuple[ArenaPolicy, ...]
    jobs: tuple[MatchJob, ...]
    games_per_pairing: int
    include_mirrors: bool
    deck_plan: str
    base_seed: int
    episode_step_limit: int
    schedule_seed: str
    manifest_version: str = ARENA_MANIFEST_VERSION
    _fingerprint_cache: str = field(
        default="", compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.manifest_version != ARENA_MANIFEST_VERSION:
            raise ArenaValidationError("unsupported arena manifest version")
        if not isinstance(self.tournament_id, str) or not self.tournament_id:
            raise ArenaValidationError("tournament_id must be non-empty")
        if self.deck_plan not in DECK_PLANS:
            raise ArenaValidationError(
                f"unknown deck plan {self.deck_plan!r}"
            )
        keys = [policy.policy_key for policy in self.policies]
        if len(set(keys)) != len(keys):
            raise ArenaValidationError(
                "tournament participants must have unique policy keys"
            )
        job_ids = [job.job_id for job in self.jobs]
        if len(set(job_ids)) != len(job_ids):
            raise ArenaValidationError("manifest job ids must be unique")

    def to_data(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "tournament_id": self.tournament_id,
            "policies": [policy.to_data() for policy in self.policies],
            "jobs": [job.to_data() for job in self.jobs],
            "games_per_pairing": self.games_per_pairing,
            "include_mirrors": self.include_mirrors,
            "deck_plan": self.deck_plan,
            "base_seed": self.base_seed,
            "episode_step_limit": self.episode_step_limit,
            "schedule_seed": self.schedule_seed,
        }

    @classmethod
    def from_data(cls, raw: object) -> ArenaManifest:
        if not isinstance(raw, Mapping):
            raise ArenaValidationError("arena manifest must be an object")
        expected = {
            "manifest_version",
            "tournament_id",
            "policies",
            "jobs",
            "games_per_pairing",
            "include_mirrors",
            "deck_plan",
            "base_seed",
            "episode_step_limit",
            "schedule_seed",
        }
        if set(raw) != expected:
            raise ArenaValidationError(
                "arena manifest keys differ from the versioned schema"
            )
        return cls(
            manifest_version=raw["manifest_version"],
            tournament_id=raw["tournament_id"],
            policies=tuple(
                ArenaPolicy.from_data(item) for item in raw["policies"]
            ),
            jobs=tuple(MatchJob.from_data(item) for item in raw["jobs"]),
            games_per_pairing=raw["games_per_pairing"],
            include_mirrors=raw["include_mirrors"],
            deck_plan=raw["deck_plan"],
            base_seed=raw["base_seed"],
            episode_step_limit=raw["episode_step_limit"],
            schedule_seed=raw["schedule_seed"],
        )

    @property
    def fingerprint(self) -> str:
        if not self._fingerprint_cache:
            object.__setattr__(
                self,
                "_fingerprint_cache",
                canonical_fingerprint(self.to_data()),
            )
        return self._fingerprint_cache

    def job_by_id(self) -> Mapping[str, MatchJob]:
        return {job.job_id: job for job in self.jobs}


def build_round_robin_manifest(
    *,
    policies: Sequence[ArenaPolicy],
    games_per_pairing: int,
    include_mirrors: bool = True,
    deck_plan: str = "default",
    base_seed: int,
    episode_step_limit: int = 10_000,
    schedule_seed: str = "",
    tournament_id: str,
) -> ArenaManifest:
    """Return a deterministic seat-swapped round-robin schedule.

    ``games_per_pairing`` counts games per pairing-and-condition and must be
    even: each seat-swapped pair contributes one game per seat under a shared
    ``policy_seed``.  Seat swaps are matched labels only — CABT exposes no
    simulator seed, so they are not common random numbers.
    """

    ordered = tuple(sorted(policies, key=lambda item: item.policy_key))
    if len({policy.policy_key for policy in ordered}) != len(ordered):
        raise ArenaValidationError(
            "tournament participants must have unique policy keys"
        )
    if not ordered or (len(ordered) < 2 and not include_mirrors):
        raise ArenaValidationError(
            "a tournament needs two participants, or mirrors enabled"
        )
    if (
        isinstance(games_per_pairing, bool)
        or not isinstance(games_per_pairing, int)
        or games_per_pairing < 2
        or games_per_pairing % 2
    ):
        raise ArenaValidationError(
            "games_per_pairing must be an even integer of at least two"
        )
    if deck_plan not in DECK_PLANS:
        raise ArenaValidationError(f"unknown deck plan {deck_plan!r}")
    _require_int(base_seed, "base_seed")

    pairings: list[tuple[ArenaPolicy, ArenaPolicy]] = []
    for first_index, policy_a in enumerate(ordered):
        if include_mirrors:
            pairings.append((policy_a, policy_a))
        for policy_b in ordered[first_index + 1 :]:
            pairings.append((policy_a, policy_b))

    pairs_per_condition = games_per_pairing // 2
    jobs: list[MatchJob] = []
    for policy_a, policy_b in pairings:
        conditions = [
            ("default_decks", policy_a, policy_b),
        ]
        if (
            deck_plan == "default_plus_swap"
            and policy_a.deck_fingerprint != policy_b.deck_fingerprint
        ):
            # A pilots B's deck and vice versa; skipped when both sides
            # already play the same list (the swap would be a duplicate).
            conditions.append(("swapped_decks", policy_b, policy_a))
        for condition, deck_owner_a, deck_owner_b in conditions:
            pairing_payload = {
                "schedule_seed": schedule_seed,
                "condition": condition,
                "policy_a": policy_a.to_data(),
                "policy_b": policy_b.to_data(),
            }
            pairing_id = canonical_fingerprint(
                {"arena_pairing": pairing_payload}
            )
            for pair_index in range(pairs_per_condition):
                pair_payload = {
                    **pairing_payload,
                    "base_seed": base_seed,
                    "pair_index": pair_index,
                }
                pair_id = canonical_fingerprint(
                    {"arena_pair": pair_payload}
                )
                policy_seed = int(
                    canonical_fingerprint(
                        {"arena_policy_seed": pair_payload}
                    )[:16],
                    16,
                )
                for seat in (0, 1):
                    job_id = canonical_fingerprint(
                        {**pair_payload, "policy_a_seat": seat}
                    )
                    jobs.append(
                        MatchJob(
                            job_id=job_id,
                            pairing_id=pairing_id,
                            pair_id=pair_id,
                            condition=condition,
                            policy_a_key=policy_a.policy_key,
                            policy_b_key=policy_b.policy_key,
                            deck_a_path=deck_owner_a.deck_path,
                            deck_a_fingerprint=(
                                deck_owner_a.deck_fingerprint
                            ),
                            deck_b_path=deck_owner_b.deck_path,
                            deck_b_fingerprint=(
                                deck_owner_b.deck_fingerprint
                            ),
                            policy_a_seat=seat,
                            base_seed=base_seed,
                            policy_seed=policy_seed,
                            pair_index=pair_index,
                            episode_step_limit=episode_step_limit,
                        )
                    )

    return ArenaManifest(
        tournament_id=tournament_id,
        policies=ordered,
        jobs=tuple(jobs),
        games_per_pairing=games_per_pairing,
        include_mirrors=include_mirrors,
        deck_plan=deck_plan,
        base_seed=base_seed,
        episode_step_limit=episode_step_limit,
        schedule_seed=schedule_seed,
    )


def pending_jobs(
    manifest: ArenaManifest,
    completed_rows: Iterable[Mapping[str, Any]],
) -> tuple[MatchJob, ...]:
    """Return unfinished jobs after strictly validating recorded results.

    A job is finished once any recorded attempt is marked
    ``terminal_attempt`` (the executor sets that on success, and on failures
    it will not retry).  Non-terminal failure rows keep the job pending.
    """

    known_ids = {job.job_id for job in manifest.jobs}
    seen_attempts: set[tuple[str, int]] = set()
    finished_ids: set[str] = set()
    for row in completed_rows:
        if not isinstance(row, Mapping):
            raise ArenaValidationError("result rows must be objects")
        if row.get("manifest_fingerprint") != manifest.fingerprint:
            raise ArenaValidationError(
                "result row belongs to a different manifest"
            )
        job_id = row.get("job_id")
        if job_id not in known_ids:
            raise ArenaValidationError(
                "result row references an unknown job"
            )
        attempt_index = row.get("attempt_index")
        if (
            isinstance(attempt_index, bool)
            or not isinstance(attempt_index, int)
            or attempt_index < 0
        ):
            raise ArenaValidationError(
                "result rows must carry a non-negative attempt_index"
            )
        attempt = (job_id, attempt_index)
        if attempt in seen_attempts:
            raise ArenaValidationError(
                "duplicate arena job attempt result"
            )
        seen_attempts.add(attempt)
        if row.get("terminal_attempt") is True:
            finished_ids.add(job_id)
    return tuple(
        job for job in manifest.jobs if job.job_id not in finished_ids
    )


__all__ = [
    "ARENA_MANIFEST_VERSION",
    "DECK_PLANS",
    "MATCH_CONDITIONS",
    "ArenaManifest",
    "ArenaPolicy",
    "ArenaValidationError",
    "MatchJob",
    "build_round_robin_manifest",
    "deck_fingerprint",
    "pending_jobs",
]
