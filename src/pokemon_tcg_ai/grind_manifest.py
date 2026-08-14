"""Versioned heuristic-only battle-grinding manifest contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HEURISTIC_GRIND_MANIFEST_VERSION = "heuristic-grind-manifest.v1"
HEURISTIC_GRIND_DECKS = (
    "configs/decks/mega_lucario_ex.csv",
    "configs/decks/dragapult_ex.csv",
    "configs/decks/tournaments/012_raging-bolt-ogerpon.csv",
    "configs/decks/tournaments/086_feraligatr-tef.csv",
    "configs/decks/tournaments/061_dudunsparce-control.csv",
    "configs/decks/tournaments/112_iron-thorns-ex.csv",
    "configs/decks/tournaments/055_joltik-box.csv",
    "configs/decks/tournaments/046_mega-charizard-x-ex.csv",
)


class HeuristicGrindManifestError(ValueError):
    pass


def heuristic_grind_manifest_fingerprint(
    value: Mapping[str, Any],
) -> str:
    payload = {
        key: item for key, item in value.items() if key != "manifest_fingerprint"
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, kw_only=True)
class HeuristicGrindJob:
    suite: str
    matchup_index: int
    policy_seed: int
    candidate_seat: int
    candidate_policy: str
    reference_policy: str
    candidate_deck: str
    reference_deck: str

    @property
    def job_id(self) -> str:
        return (
            f"heuristic:{self.suite}:matchup:{self.matchup_index}:"
            f"seed:{self.policy_seed}:seat:{self.candidate_seat}"
        )


@dataclass(frozen=True, kw_only=True)
class HeuristicGrindManifest:
    candidate_policy: str
    decks: tuple[str, ...]
    policy_seeds: tuple[int, ...]
    jobs: tuple[HeuristicGrindJob, ...]
    simulator_rng_controlled: bool
    excluded_policies: tuple[str, ...]
    manifest_fingerprint: str
    version: str = HEURISTIC_GRIND_MANIFEST_VERSION

    def __post_init__(self) -> None:
        if self.version != HEURISTIC_GRIND_MANIFEST_VERSION:
            raise HeuristicGrindManifestError("unsupported grind manifest version")
        if self.candidate_policy != "strategic":
            raise HeuristicGrindManifestError(
                "heuristic grind candidate must be strategic"
            )
        if self.simulator_rng_controlled:
            raise HeuristicGrindManifestError(
                "CABT simulator RNG must be recorded as uncontrolled"
            )
        if tuple(self.decks) != HEURISTIC_GRIND_DECKS:
            raise HeuristicGrindManifestError(
                "heuristic grind deck order differs from the frozen eight-deck list"
            )
        if self.policy_seeds != tuple(range(10)):
            raise HeuristicGrindManifestError(
                "heuristic grind requires policy seeds zero through nine"
            )
        if "strategic_search" not in self.excluded_policies:
            raise HeuristicGrindManifestError(
                "heuristic grind must explicitly exclude strategic_search"
            )
        if any(
            job.candidate_policy in self.excluded_policies
            or job.reference_policy in self.excluded_policies
            for job in self.jobs
        ):
            raise HeuristicGrindManifestError(
                "excluded search policy appears in heuristic schedule"
            )
        if len(self.jobs) != 520 or len({job.job_id for job in self.jobs}) != 520:
            raise HeuristicGrindManifestError(
                "heuristic grind schedule must contain 520 unique games"
            )
        expected_suites = {
            "mirror_random": 160,
            "mirror_generic": 160,
            "cross_style_ring_generic": 160,
            "reviewed_native_mirror": 40,
        }
        actual = {
            suite: sum(job.suite == suite for job in self.jobs)
            for suite in expected_suites
        }
        if actual != expected_suites:
            raise HeuristicGrindManifestError(
                "heuristic grind suite counts disagree"
            )


def _expand_jobs(raw: Mapping[str, Any]) -> tuple[HeuristicGrindJob, ...]:
    candidate_policy = str(raw["candidate_policy"])
    decks = tuple(str(item) for item in raw["decks"])
    seeds = tuple(int(item) for item in raw["policy_seeds"])
    jobs: list[HeuristicGrindJob] = []

    def add(
        suite: str,
        matchup_index: int,
        candidate_deck: str,
        reference_deck: str,
        reference_policy: str,
    ) -> None:
        for seed in seeds:
            for seat in (0, 1):
                jobs.append(
                    HeuristicGrindJob(
                        suite=suite,
                        matchup_index=matchup_index,
                        policy_seed=seed,
                        candidate_seat=seat,
                        candidate_policy=candidate_policy,
                        reference_policy=reference_policy,
                        candidate_deck=candidate_deck,
                        reference_deck=reference_deck,
                    )
                )

    for index, deck in enumerate(decks):
        add("mirror_random", index, deck, deck, "random")
        add("mirror_generic", index, deck, deck, "generic")
        add(
            "cross_style_ring_generic",
            index,
            deck,
            decks[(index + 1) % len(decks)],
            "generic",
        )
    add("reviewed_native_mirror", 0, decks[0], decks[0], "lucario")
    add("reviewed_native_mirror", 1, decks[1], decks[1], "dragapult")
    return tuple(jobs)


def load_heuristic_grind_manifest(
    source: str | Path | Mapping[str, Any],
) -> HeuristicGrindManifest:
    if isinstance(source, Mapping):
        raw = json.loads(json.dumps(source))
    else:
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    required = {
        "version",
        "candidate_policy",
        "decks",
        "policy_seeds",
        "simulator_rng_controlled",
        "excluded_policies",
        "expected_game_count",
        "trace_format",
        "manifest_fingerprint",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise HeuristicGrindManifestError("grind manifest keys differ from schema")
    if raw["expected_game_count"] != 520:
        raise HeuristicGrindManifestError("grind manifest game count is invalid")
    if raw["trace_format"] != "heuristic-decision-trace.v2.ndjson":
        raise HeuristicGrindManifestError("grind manifest trace format is invalid")
    if raw["manifest_fingerprint"] != heuristic_grind_manifest_fingerprint(raw):
        raise HeuristicGrindManifestError("grind manifest fingerprint mismatch")
    jobs = _expand_jobs(raw)
    return HeuristicGrindManifest(
        version=raw["version"],
        candidate_policy=raw["candidate_policy"],
        decks=tuple(raw["decks"]),
        policy_seeds=tuple(raw["policy_seeds"]),
        jobs=jobs,
        simulator_rng_controlled=raw["simulator_rng_controlled"],
        excluded_policies=tuple(raw["excluded_policies"]),
        manifest_fingerprint=raw["manifest_fingerprint"],
    )


__all__ = [
    "HEURISTIC_GRIND_DECKS",
    "HEURISTIC_GRIND_MANIFEST_VERSION",
    "HeuristicGrindJob",
    "HeuristicGrindManifest",
    "HeuristicGrindManifestError",
    "heuristic_grind_manifest_fingerprint",
    "load_heuristic_grind_manifest",
]
