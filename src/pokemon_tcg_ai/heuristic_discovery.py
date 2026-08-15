"""Frozen heuristic discovery schedule, execution identity, and analysis.

This module turns the broad empirical baseline plan into an auditable,
resumable arena workload.  The strategic heuristic is always policy A;
``strategic_search`` is prohibited.  Native mirrors isolate policy quality,
while cross-archetype jobs deliberately measure practical deck matchups.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pokemon_tcg_ai.arena.schedule import MatchJob, deck_fingerprint
from pokemon_tcg_ai.arena.stats import wilson_interval
from pokemon_tcg_ai.grind_manifest import HEURISTIC_GRIND_DECKS
from pokemon_tcg_ai.heuristics.trace import HEURISTIC_DECISION_TRACE_VERSION
from pokemon_tcg_ai.learning.contracts import canonical_fingerprint


HEURISTIC_DISCOVERY_PLAN_VERSION = "heuristic-discovery-plan.v1"
HEURISTIC_DISCOVERY_EXECUTION_VERSION = "heuristic-discovery-execution.v1"
HEURISTIC_DISCOVERY_REPORT_VERSION = "heuristic-discovery-report.v2"
HEURISTIC_DISCOVERY_TRACE_FORMAT = "heuristic-arena-trace-envelope.v1"
EXECUTION_MANIFEST_FILENAME = "manifest.json"
TRACE_GLOBS = ("traces-*.jsonl", "traces-*.jsonl.gz")

SPECIALIST_NATIVE_DECKS = (
    (
        "lucario",
        "notebook_splits/"
        "yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/"
        "generated/deck.csv",
    ),
    (
        "dragapult",
        "notebook_splits/"
        "zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv",
    ),
    (
        "archaludon",
        "notebook_splits/"
        "masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie/"
        "generated/deck.csv",
    ),
    (
        "alakazam",
        "notebook_splits/"
        "ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th/"
        "generated/deck.csv",
    ),
    (
        "crustle",
        "notebook_splits/biohack44-beating-the-day-2-new/generated/deck.csv",
    ),
    (
        "garchomp",
        "notebook_splits/"
        "masamikobayashi-a-sample-cynthia-garchomp-ex-deck/"
        "generated/deck.csv",
    ),
    (
        "library_out",
        "notebook_splits/"
        "soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk/"
        "generated/deck.csv",
    ),
    (
        "kiyotah_dragapult",
        "notebook_splits/"
        "zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv",
    ),
    ("iono", "configs/decks/iono.csv"),
    ("abomasnow", "configs/decks/mega_abomasnow_ex.csv"),
    (
        "kiyotah_lucario",
        "notebook_splits/"
        "yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/"
        "generated/deck.csv",
    ),
)

REPRESENTATIVE_SPECIALISTS = (
    "lucario",
    "dragapult",
    "archaludon",
    "crustle",
    "library_out",
    "iono",
)

EXPECTED_SUITE_GAME_COUNTS = {
    "mirror_random": 160,
    "mirror_generic": 160,
    "cross_style_ring_generic": 160,
    "native_specialist_mirror": 220,
    "first_floor": 16,
    "cross_archetype_discovery": 288,
}


class HeuristicDiscoveryError(ValueError):
    """The discovery plan, persisted run, or output is inconsistent."""


def _fingerprint_without_signature(raw: Mapping[str, Any]) -> str:
    return canonical_fingerprint(
        {key: value for key, value in raw.items() if key != "manifest_fingerprint"}
    )


@dataclass(frozen=True, kw_only=True)
class DiscoveryJob:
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
            f"discovery:{self.suite}:matchup:{self.matchup_index}:"
            f"seed:{self.policy_seed}:seat:{self.candidate_seat}"
        )

    def to_data(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "matchup_index": self.matchup_index,
            "policy_seed": self.policy_seed,
            "candidate_seat": self.candidate_seat,
            "candidate_policy": self.candidate_policy,
            "reference_policy": self.reference_policy,
            "candidate_deck": self.candidate_deck,
            "reference_deck": self.reference_deck,
        }

    @classmethod
    def from_data(cls, raw: object) -> DiscoveryJob:
        expected = {
            "suite",
            "matchup_index",
            "policy_seed",
            "candidate_seat",
            "candidate_policy",
            "reference_policy",
            "candidate_deck",
            "reference_deck",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise HeuristicDiscoveryError("discovery job keys differ from schema")
        return cls(**{key: raw[key] for key in expected})


@dataclass(frozen=True, kw_only=True)
class HeuristicDiscoveryPlan:
    evaluation_id: str
    candidate_policy: str
    decks: tuple[str, ...]
    specialist_native_decks: tuple[tuple[str, str], ...]
    representative_specialists: tuple[str, ...]
    full_policy_seeds: tuple[int, ...]
    cross_policy_seeds: tuple[int, ...]
    floor_policy_seeds: tuple[int, ...]
    reserved_holdout_policy_seeds: tuple[int, ...]
    simulator_rng_controlled: bool
    excluded_policies: tuple[str, ...]
    expected_suite_game_counts: Mapping[str, int]
    trace_format: str
    manifest_fingerprint: str
    jobs: tuple[DiscoveryJob, ...]
    version: str = HEURISTIC_DISCOVERY_PLAN_VERSION

    def __post_init__(self) -> None:
        if self.version != HEURISTIC_DISCOVERY_PLAN_VERSION:
            raise HeuristicDiscoveryError("unsupported discovery plan version")
        if self.candidate_policy != "strategic":
            raise HeuristicDiscoveryError("discovery candidate must be strategic")
        if self.simulator_rng_controlled:
            raise HeuristicDiscoveryError("CABT simulator RNG must be uncontrolled")
        if self.decks != HEURISTIC_GRIND_DECKS:
            raise HeuristicDiscoveryError("discovery deck panel is not frozen")
        if self.specialist_native_decks != SPECIALIST_NATIVE_DECKS:
            raise HeuristicDiscoveryError("specialist native decks differ")
        if self.representative_specialists != REPRESENTATIVE_SPECIALISTS:
            raise HeuristicDiscoveryError("representative specialist panel differs")
        if self.full_policy_seeds != tuple(range(10)):
            raise HeuristicDiscoveryError("full suites require seeds zero through nine")
        if self.cross_policy_seeds != (10, 11, 12):
            raise HeuristicDiscoveryError(
                "cross discovery requires seeds 10 through 12"
            )
        if self.floor_policy_seeds != (13,):
            raise HeuristicDiscoveryError("first-policy floor requires seed 13")
        if self.reserved_holdout_policy_seeds != tuple(range(100, 110)):
            raise HeuristicDiscoveryError("holdout seeds must remain 100 through 109")
        used = {
            *self.full_policy_seeds,
            *self.cross_policy_seeds,
            *self.floor_policy_seeds,
        }
        if used.intersection(self.reserved_holdout_policy_seeds):
            raise HeuristicDiscoveryError(
                "holdout policy seeds appear in discovery jobs"
            )
        if "strategic_search" not in self.excluded_policies:
            raise HeuristicDiscoveryError("search must be explicitly excluded")
        if self.trace_format != HEURISTIC_DISCOVERY_TRACE_FORMAT:
            raise HeuristicDiscoveryError("unsupported discovery trace format")
        if dict(self.expected_suite_game_counts) != EXPECTED_SUITE_GAME_COUNTS:
            raise HeuristicDiscoveryError("discovery suite counts differ")
        actual = Counter(job.suite for job in self.jobs)
        if dict(actual) != EXPECTED_SUITE_GAME_COUNTS:
            raise HeuristicDiscoveryError("expanded discovery suite counts differ")
        if len(self.jobs) != 1004 or len({job.job_id for job in self.jobs}) != 1004:
            raise HeuristicDiscoveryError("discovery requires 1,004 unique games")
        if any(
            job.candidate_policy in self.excluded_policies
            or job.reference_policy in self.excluded_policies
            for job in self.jobs
        ):
            raise HeuristicDiscoveryError("excluded policy appears in discovery jobs")

    @property
    def all_policy_seeds(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    job.policy_seed
                    for job in self.jobs
                }
            )
        )


def _expand_discovery_jobs(raw: Mapping[str, Any]) -> tuple[DiscoveryJob, ...]:
    candidate = str(raw["candidate_policy"])
    decks = tuple(str(path) for path in raw["decks"])
    native = dict(SPECIALIST_NATIVE_DECKS)
    full_seeds = tuple(int(seed) for seed in raw["full_policy_seeds"])
    cross_seeds = tuple(int(seed) for seed in raw["cross_policy_seeds"])
    floor_seeds = tuple(int(seed) for seed in raw["floor_policy_seeds"])
    jobs: list[DiscoveryJob] = []

    def add(
        suite: str,
        matchup_index: int,
        candidate_deck: str,
        reference_deck: str,
        reference_policy: str,
        seeds: Sequence[int],
    ) -> None:
        for seed in seeds:
            for seat in (0, 1):
                jobs.append(
                    DiscoveryJob(
                        suite=suite,
                        matchup_index=matchup_index,
                        policy_seed=seed,
                        candidate_seat=seat,
                        candidate_policy=candidate,
                        reference_policy=reference_policy,
                        candidate_deck=candidate_deck,
                        reference_deck=reference_deck,
                    )
                )

    for deck_index, deck in enumerate(decks):
        add("mirror_random", deck_index, deck, deck, "random", full_seeds)
        add("mirror_generic", deck_index, deck, deck, "generic", full_seeds)
        add(
            "cross_style_ring_generic",
            deck_index,
            deck,
            decks[(deck_index + 1) % len(decks)],
            "generic",
            full_seeds,
        )
    for specialist_index, (policy, deck) in enumerate(SPECIALIST_NATIVE_DECKS):
        add(
            "native_specialist_mirror",
            specialist_index,
            deck,
            deck,
            policy,
            full_seeds,
        )
    for deck_index, deck in enumerate(decks):
        add("first_floor", deck_index, deck, deck, "first", floor_seeds)
    for deck_index, deck in enumerate(decks):
        for specialist_index, policy in enumerate(REPRESENTATIVE_SPECIALISTS):
            add(
                "cross_archetype_discovery",
                deck_index * len(REPRESENTATIVE_SPECIALISTS) + specialist_index,
                deck,
                native[policy],
                policy,
                cross_seeds,
            )
    return tuple(jobs)


def load_heuristic_discovery_plan(
    source: str | Path | Mapping[str, Any],
) -> HeuristicDiscoveryPlan:
    raw = (
        json.loads(json.dumps(source))
        if isinstance(source, Mapping)
        else json.loads(Path(source).read_text(encoding="utf-8"))
    )
    required = {
        "version",
        "evaluation_id",
        "candidate_policy",
        "decks",
        "specialist_native_decks",
        "representative_specialists",
        "full_policy_seeds",
        "cross_policy_seeds",
        "floor_policy_seeds",
        "reserved_holdout_policy_seeds",
        "simulator_rng_controlled",
        "excluded_policies",
        "expected_suite_game_counts",
        "expected_game_count",
        "trace_format",
        "manifest_fingerprint",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise HeuristicDiscoveryError("discovery plan keys differ from schema")
    if raw["manifest_fingerprint"] != _fingerprint_without_signature(raw):
        raise HeuristicDiscoveryError("discovery plan fingerprint mismatch")
    if raw["expected_game_count"] != 1004:
        raise HeuristicDiscoveryError("discovery game count must be 1,004")
    native = tuple(
        (policy, str(raw["specialist_native_decks"][policy]))
        for policy, _path in SPECIALIST_NATIVE_DECKS
    )
    plan = HeuristicDiscoveryPlan(
        version=raw["version"],
        evaluation_id=raw["evaluation_id"],
        candidate_policy=raw["candidate_policy"],
        decks=tuple(raw["decks"]),
        specialist_native_decks=native,
        representative_specialists=tuple(raw["representative_specialists"]),
        full_policy_seeds=tuple(raw["full_policy_seeds"]),
        cross_policy_seeds=tuple(raw["cross_policy_seeds"]),
        floor_policy_seeds=tuple(raw["floor_policy_seeds"]),
        reserved_holdout_policy_seeds=tuple(
            raw["reserved_holdout_policy_seeds"]
        ),
        simulator_rng_controlled=raw["simulator_rng_controlled"],
        excluded_policies=tuple(raw["excluded_policies"]),
        expected_suite_game_counts=dict(raw["expected_suite_game_counts"]),
        trace_format=raw["trace_format"],
        manifest_fingerprint=raw["manifest_fingerprint"],
        jobs=_expand_discovery_jobs(raw),
    )
    return plan


@dataclass(frozen=True, kw_only=True)
class ExecutionJob:
    discovery: DiscoveryJob
    arena: MatchJob

    def to_data(self) -> dict[str, Any]:
        return {"discovery": self.discovery.to_data(), "arena": self.arena.to_data()}

    @classmethod
    def from_data(cls, raw: object) -> ExecutionJob:
        if not isinstance(raw, Mapping) or set(raw) != {"discovery", "arena"}:
            raise HeuristicDiscoveryError("execution job keys differ from schema")
        return cls(
            discovery=DiscoveryJob.from_data(raw["discovery"]),
            arena=MatchJob.from_data(raw["arena"]),
        )


@dataclass(frozen=True, kw_only=True)
class HeuristicDiscoveryExecution:
    evaluation_id: str
    plan_fingerprint: str
    card_db_path: str
    episode_step_limit: int
    execution_jobs: tuple[ExecutionJob, ...]
    version: str = HEURISTIC_DISCOVERY_EXECUTION_VERSION
    _fingerprint_cache: str = field(default="", compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.version != HEURISTIC_DISCOVERY_EXECUTION_VERSION:
            raise HeuristicDiscoveryError("unsupported execution version")
        if self.episode_step_limit <= 0:
            raise HeuristicDiscoveryError("episode step limit must be positive")
        arena_ids = [item.arena.job_id for item in self.execution_jobs]
        discovery_ids = [item.discovery.job_id for item in self.execution_jobs]
        if len(arena_ids) != len(set(arena_ids)) or len(discovery_ids) != len(
            set(discovery_ids)
        ):
            raise HeuristicDiscoveryError("execution job identities must be unique")
        if len(self.execution_jobs) != 1004:
            raise HeuristicDiscoveryError("execution must contain 1,004 jobs")
        for item in self.execution_jobs:
            discovery = item.discovery
            arena = item.arena
            if (
                arena.policy_a_key != discovery.candidate_policy
                or arena.policy_b_key != discovery.reference_policy
                or arena.deck_a_path != discovery.candidate_deck
                or arena.deck_b_path != discovery.reference_deck
                or arena.policy_a_seat != discovery.candidate_seat
                or arena.policy_seed != discovery.policy_seed
                or arena.episode_step_limit != self.episode_step_limit
            ):
                raise HeuristicDiscoveryError(
                    "arena execution job differs from discovery job"
                )

    @property
    def jobs(self) -> tuple[MatchJob, ...]:
        return tuple(item.arena for item in self.execution_jobs)

    @property
    def discovery_by_job_id(self) -> Mapping[str, DiscoveryJob]:
        return {item.arena.job_id: item.discovery for item in self.execution_jobs}

    @property
    def deck_paths(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                path
                for item in self.execution_jobs
                for path in (
                    item.discovery.candidate_deck,
                    item.discovery.reference_deck,
                )
            )
        )

    def to_data(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "evaluation_id": self.evaluation_id,
            "plan_fingerprint": self.plan_fingerprint,
            "card_db_path": self.card_db_path,
            "episode_step_limit": self.episode_step_limit,
            "execution_jobs": [item.to_data() for item in self.execution_jobs],
        }

    @property
    def fingerprint(self) -> str:
        if not self._fingerprint_cache:
            object.__setattr__(
                self,
                "_fingerprint_cache",
                canonical_fingerprint(self.to_data()),
            )
        return self._fingerprint_cache

    @classmethod
    def from_data(cls, raw: object) -> HeuristicDiscoveryExecution:
        expected = {
            "version",
            "evaluation_id",
            "plan_fingerprint",
            "card_db_path",
            "episode_step_limit",
            "execution_jobs",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise HeuristicDiscoveryError("execution manifest keys differ")
        return cls(
            version=raw["version"],
            evaluation_id=raw["evaluation_id"],
            plan_fingerprint=raw["plan_fingerprint"],
            card_db_path=raw["card_db_path"],
            episode_step_limit=raw["episode_step_limit"],
            execution_jobs=tuple(
                ExecutionJob.from_data(item) for item in raw["execution_jobs"]
            ),
        )


def build_discovery_execution(
    plan: HeuristicDiscoveryPlan,
    *,
    deck_card_ids: Mapping[str, Sequence[int]],
    card_db_path: str,
    episode_step_limit: int,
) -> HeuristicDiscoveryExecution:
    required_paths = {
        path
        for job in plan.jobs
        for path in (job.candidate_deck, job.reference_deck)
    }
    if set(deck_card_ids) != required_paths:
        raise HeuristicDiscoveryError("resolved execution decks differ from plan")
    fingerprints = {
        path: deck_fingerprint(tuple(cards)) for path, cards in deck_card_ids.items()
    }
    execution_jobs: list[ExecutionJob] = []
    for job in plan.jobs:
        pairing_payload = {
            "plan_fingerprint": plan.manifest_fingerprint,
            "suite": job.suite,
            "matchup_index": job.matchup_index,
            "candidate_policy": job.candidate_policy,
            "reference_policy": job.reference_policy,
            "candidate_deck": job.candidate_deck,
            "reference_deck": job.reference_deck,
        }
        pair_payload = {**pairing_payload, "policy_seed": job.policy_seed}
        arena = MatchJob(
            job_id=canonical_fingerprint(
                {**pair_payload, "candidate_seat": job.candidate_seat}
            ),
            pairing_id=canonical_fingerprint(pairing_payload),
            pair_id=canonical_fingerprint(pair_payload),
            condition=(
                "default_decks"
                if job.candidate_deck == job.reference_deck
                else "cross_deck"
            ),
            policy_a_key=job.candidate_policy,
            policy_b_key=job.reference_policy,
            deck_a_path=job.candidate_deck,
            deck_a_fingerprint=fingerprints[job.candidate_deck],
            deck_b_path=job.reference_deck,
            deck_b_fingerprint=fingerprints[job.reference_deck],
            policy_a_seat=job.candidate_seat,
            base_seed=0,
            policy_seed=job.policy_seed,
            pair_index=job.policy_seed,
            episode_step_limit=episode_step_limit,
        )
        execution_jobs.append(ExecutionJob(discovery=job, arena=arena))
    return HeuristicDiscoveryExecution(
        evaluation_id=plan.evaluation_id,
        plan_fingerprint=plan.manifest_fingerprint,
        card_db_path=card_db_path,
        episode_step_limit=episode_step_limit,
        execution_jobs=tuple(execution_jobs),
    )


def write_discovery_execution(
    execution: HeuristicDiscoveryExecution, out_dir: Path
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / EXECUTION_MANIFEST_FILENAME
    payload = {
        "manifest": execution.to_data(),
        "manifest_fingerprint": execution.fingerprint,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def read_discovery_execution(out_dir: Path) -> HeuristicDiscoveryExecution:
    raw = json.loads(
        (Path(out_dir) / EXECUTION_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    if not isinstance(raw, Mapping) or set(raw) != {
        "manifest",
        "manifest_fingerprint",
    }:
        raise HeuristicDiscoveryError("stored execution wrapper differs")
    execution = HeuristicDiscoveryExecution.from_data(raw["manifest"])
    if raw["manifest_fingerprint"] != execution.fingerprint:
        raise HeuristicDiscoveryError("stored execution fingerprint mismatch")
    return execution


def iter_discovery_trace_rows(out_dir: Path) -> Iterable[dict[str, Any]]:
    paths = sorted(
        path
        for pattern in TRACE_GLOBS
        for path in Path(out_dir).glob(pattern)
    )
    for path in paths:
        opener = (
            gzip.open(path, "rt", encoding="utf-8")
            if path.suffix == ".gz"
            else path.open("r", encoding="utf-8")
        )
        with opener as handle:
            line_index = 0
            while True:
                try:
                    line = handle.readline()
                except (EOFError, gzip.BadGzipFile):
                    # A killed worker can leave only its final gzip member
                    # incomplete. Every prior member/line remains valid.
                    break
                if not line:
                    break
                line_index += 1
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as exc:
                    try:
                        has_more = bool(handle.readline())
                    except (EOFError, gzip.BadGzipFile):
                        has_more = False
                    if not has_more:
                        break
                    raise HeuristicDiscoveryError(
                        f"corrupt trace line {line_index} in {path}"
                    ) from exc
                if not isinstance(raw, dict):
                    raise HeuristicDiscoveryError(
                        "trace envelope must be an object"
                    )
                yield raw


def load_discovery_traces(
    out_dir: Path,
    execution: HeuristicDiscoveryExecution,
    selected_results: Mapping[str, Mapping[str, Any]],
    diagnostics: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Load the decision traces belonging to each job's retained attempt.

    A worker that dies mid-game is rebuilt and its job re-executed under the
    *same* ``attempt_index`` -- the index only advances for attempts that
    recorded a result row. The abandoned execution's envelopes stay in the
    trace log, and because CABT match RNG is uncontrolled they describe a
    different game than the one that was retained.

    Such orphans are discarded rather than treated as corruption, but silently
    dropping envelopes could hide genuine loss, so every fingerprint the
    retained result telemetry declares must still be matched by exactly one
    envelope. Pass ``diagnostics`` to receive the orphan count.
    """

    known = {job.job_id for job in execution.jobs}
    selected_attempts = {
        job_id: int(row["attempt_index"])
        for job_id, row in selected_results.items()
        if row.get("statuses")
    }
    traces: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    orphaned = 0
    required = {
        "envelope_version",
        "manifest_fingerprint",
        "job_id",
        "attempt_index",
        "role",
        "decision_index",
        "trace",
    }
    for raw in iter_discovery_trace_rows(out_dir):
        if set(raw) != required:
            raise HeuristicDiscoveryError("trace envelope keys differ")
        if raw["envelope_version"] != HEURISTIC_DISCOVERY_TRACE_FORMAT:
            raise HeuristicDiscoveryError("unsupported trace envelope")
        if raw["manifest_fingerprint"] != execution.fingerprint:
            raise HeuristicDiscoveryError("trace belongs to another execution")
        job_id = raw["job_id"]
        if job_id not in known:
            raise HeuristicDiscoveryError("trace references unknown job")
        attempt = int(raw["attempt_index"])
        if selected_attempts.get(job_id) != attempt:
            continue
        trace_data = _validate_trace_data(raw["trace"])
        role = str(raw["role"])
        decision_index = int(raw["decision_index"])
        expected_fingerprints = selected_results[job_id].get(
            "heuristic_trace_fingerprints", {}
        ).get(role, ())
        if (
            decision_index < 0
            or decision_index >= len(expected_fingerprints)
            or trace_data["trace_fingerprint"]
            != expected_fingerprints[decision_index]
        ):
            # An abandoned execution reusing this attempt index; it does not
            # describe the retained game. Completeness is checked below.
            orphaned += 1
            continue
        key = (job_id, attempt, role, decision_index)
        if key in traces:
            raise HeuristicDiscoveryError("duplicate selected trace envelope")
        traces[key] = {
            "job_id": job_id,
            "attempt_index": attempt,
            "role": role,
            "decision_index": decision_index,
            "trace_fingerprint": trace_data["trace_fingerprint"],
            "category": _trace_category(trace_data),
            **_trace_decision_structure(trace_data),
        }

    # Discarding orphans is only safe if nothing the retained telemetry
    # declares went missing with them.
    missing: list[tuple[str, str, int]] = []
    for job_id, attempt in selected_attempts.items():
        declared = selected_results[job_id].get("heuristic_trace_fingerprints", {})
        for role, fingerprints in declared.items():
            for decision_index in range(len(fingerprints)):
                if (job_id, attempt, str(role), decision_index) not in traces:
                    missing.append((job_id, str(role), decision_index))
    if missing:
        job_id, role, decision_index = missing[0]
        raise HeuristicDiscoveryError(
            f"{len(missing)} declared trace(s) have no matching envelope, "
            f"first {job_id[:12]}… role {role} decision {decision_index}"
        )

    if diagnostics is not None:
        diagnostics["orphaned_trace_envelopes"] = orphaned
        diagnostics["retained_trace_envelopes"] = len(traces)

    return tuple(traces[key] for key in sorted(traces))


def _validate_trace_data(raw: object) -> Mapping[str, Any]:
    expected = {
        "schema_version",
        "trace_id",
        "baseline_version",
        "strategic_state_fingerprint",
        "prompt_fingerprint",
        "selected_candidate_id",
        "selected_indices",
        "retained_candidates",
        "comparisons",
        "agenda_before",
        "agenda_after",
        "probability_estimates",
        "opponent_scenario_evidence",
        "tactical_probe_results",
        "fallback",
        "trace_fingerprint",
    }
    if not isinstance(raw, Mapping) or set(raw) != expected:
        raise HeuristicDiscoveryError("decision trace keys differ from schema")
    if raw["schema_version"] != HEURISTIC_DECISION_TRACE_VERSION:
        raise HeuristicDiscoveryError("discovery needs current decision traces")
    candidates = raw["retained_candidates"]
    if not isinstance(candidates, list):
        raise HeuristicDiscoveryError("decision trace candidates are invalid")
    candidate_ids = [
        item.get("candidate_id")
        for item in candidates
        if isinstance(item, Mapping)
    ]
    if (
        len(candidate_ids) != len(candidates)
        or len(candidate_ids) != len(set(candidate_ids))
        or raw["selected_candidate_id"] not in candidate_ids
    ):
        raise HeuristicDiscoveryError("decision trace candidate identity is invalid")
    unsigned = {
        key: value for key, value in raw.items() if key != "trace_fingerprint"
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            unsigned,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if raw["trace_fingerprint"] != fingerprint:
        raise HeuristicDiscoveryError("decision trace fingerprint mismatch")
    return raw


def _percentile(values: Sequence[int | float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, int(probability * len(ordered))))
    return ordered[index]


def _rate_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    recorded = [record for record in records if record.get("result") is not None]
    legal = [record for record in recorded if record["result"].get("legal_completion")]
    outcomes = Counter(record["result"].get("outcome_a") for record in legal)
    games = len(legal)
    wins = outcomes["win"]
    draws = outcomes["draw"]
    losses = outcomes["loss"]
    low, high = wilson_interval(wins, games) if games else (0.0, 1.0)
    steps = [int(record["result"].get("step_count", 0)) for record in legal]
    final_turns = [
        int(record["result"]["final_turn"])
        for record in legal
        if record["result"].get("final_turn") is not None
    ]
    terminal_reasons = Counter(
        str(record["result"]["terminal_reason"])
        for record in legal
        if record["result"].get("terminal_reason") is not None
    )
    return {
        "scheduled_games": len(records),
        "recorded_games": len(recorded),
        "legal_games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / games if games else None,
        "win_rate_ci95": [low, high] if games else None,
        "score_rate": (wins + 0.5 * draws) / games if games else None,
        "step_count_p50": _percentile(steps, 0.50),
        "step_count_p95": _percentile(steps, 0.95),
        "final_turn_p50": _percentile(final_turns, 0.50),
        "terminal_reason_counts": dict(sorted(terminal_reasons.items())),
    }


def _group_blocks(
    records: Sequence[Mapping[str, Any]],
    key_names: Sequence[str],
    key_fn: Any,
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for record in records:
        key = tuple(key_fn(record))
        groups.setdefault(key, []).append(record)
    return [
        {
            **dict(zip(key_names, key, strict=True)),
            **_rate_block(group),
        }
        for key, group in sorted(
            groups.items(), key=lambda item: tuple(map(str, item[0]))
        )
    ]


def _trace_category(trace: Mapping[str, Any]) -> str:
    selected_id = trace["selected_candidate_id"]
    selected = next(
        row
        for row in trace["retained_candidates"]
        if row["candidate_id"] == selected_id
    )
    fallback = trace.get("fallback") or {}
    # The baseline always generates an emergency candidate and may select it
    # when it is the only legal choice.  Likewise, unresolved transition
    # fields describe model uncertainty rather than a failed decision.  Only
    # an actual fallback error belongs in the robustness routing bucket.
    if fallback.get("error"):
        return "robustness"
    identity = selected.get("semantic_identity") or {}
    tags = " ".join(str(tag).lower() for tag in identity.get("role_tags", ()))
    if any(
        token in tags
        for token in ("attack", "damage", "knockout", "retreat", "switch")
    ):
        return "tactical"
    if any(token in tags for token in ("setup", "bench", "evolve", "basic", "develop")):
        return "setup"
    if any(
        token in tags
        for token in (
            "energy",
            "draw",
            "search",
            "discard",
            "supporter",
            "item",
            "stadium",
            "resource",
        )
    ):
        return "resource"
    return "strategic"


def _trace_decision_structure(trace: Mapping[str, Any]) -> dict[str, Any]:
    selected_id = trace["selected_candidate_id"]
    selected = next(
        row
        for row in trace["retained_candidates"]
        if row["candidate_id"] == selected_id
    )
    fallback = trace.get("fallback") or {}
    generation = fallback.get("generation_report") or {}
    component_scores = selected.get("component_scores") or ()
    assessment = selected.get("assessment") or {}
    return {
        "legal_selection_count": int(
            generation.get("legal_selection_count", 0)
        ),
        "fallback_candidate_selected": bool(
            fallback.get("selected_as_fallback")
        ),
        "selected_transition_unresolved": bool(
            selected.get("transition_unresolved_fields")
        ),
        "selected_assessment_confidence": float(
            assessment.get("confidence", 0.0)
        ),
        "available_component_codes": sorted(
            str(component["code"])
            for component in component_scores
            if not component.get("missing_inputs")
        ),
    }


def build_discovery_report(
    execution: HeuristicDiscoveryExecution,
    selected_results: Mapping[str, Mapping[str, Any]],
    traces: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    discovery_by_id = execution.discovery_by_job_id
    records = [
        {
            "job_id": job.job_id,
            "discovery": discovery_by_id[job.job_id],
            "result": selected_results.get(job.job_id),
        }
        for job in execution.jobs
    ]
    suite_rows = _group_blocks(
        records,
        ("suite",),
        lambda row: (row["discovery"].suite,),
    )
    matchup_cells = _group_blocks(
        records,
        ("suite", "candidate_deck", "reference_policy", "reference_deck"),
        lambda row: (
            row["discovery"].suite,
            row["discovery"].candidate_deck,
            row["discovery"].reference_policy,
            row["discovery"].reference_deck,
        ),
    )
    matchup_cells.sort(
        key=lambda row: (
            row["score_rate"] is None,
            row["score_rate"] if row["score_rate"] is not None else 2.0,
            row["suite"],
            row["candidate_deck"],
            row["reference_policy"],
        )
    )
    deck_rows = _group_blocks(
        records,
        ("candidate_deck",),
        lambda row: (row["discovery"].candidate_deck,),
    )
    opponent_rows = _group_blocks(
        records,
        ("reference_policy",),
        lambda row: (row["discovery"].reference_policy,),
    )
    seat_rows = _group_blocks(
        records,
        ("candidate_seat",),
        lambda row: (row["discovery"].candidate_seat,),
    )
    issue_counts: Counter[str] = Counter()
    recorded_rows = [row for row in records if row["result"] is not None]
    for record in recorded_rows:
        issue_counts.update(record["result"].get("completion_issues", ()))

    telemetry_rows = [
        row["result"].get("telemetry_a")
        for row in recorded_rows
        if row["result"].get("telemetry_a") is not None
    ]
    decisions = sum(int(row["decisions"]) for row in telemetry_rows)
    latency_count = sum(int(row["decision_latency"]["count"]) for row in telemetry_rows)
    latency_total = sum(
        float(row["decision_latency"]["total_seconds"]) for row in telemetry_rows
    )

    result_by_job = {
        row["job_id"]: row["result"] for row in recorded_rows
    }
    trace_categories: Counter[tuple[str, str]] = Counter()
    for envelope in traces:
        outcome = str(result_by_job[envelope["job_id"]].get("outcome_a"))
        trace_categories[(outcome, str(envelope["category"]))] += 1

    trace_count = len(traces)
    multi_choice_count = sum(
        int(envelope.get("legal_selection_count", 0)) > 1
        for envelope in traces
    )
    fallback_candidate_selected_count = sum(
        bool(envelope.get("fallback_candidate_selected"))
        for envelope in traces
    )
    fallback_with_alternatives_count = sum(
        bool(envelope.get("fallback_candidate_selected"))
        and int(envelope.get("legal_selection_count", 0)) > 1
        for envelope in traces
    )
    unresolved_transition_count = sum(
        bool(envelope.get("selected_transition_unresolved"))
        for envelope in traces
    )
    assessment_confidences = [
        float(envelope.get("selected_assessment_confidence", 0.0))
        for envelope in traces
    ]
    available_component_counts: Counter[str] = Counter()
    for envelope in traces:
        available_component_counts.update(
            str(code)
            for code in envelope.get("available_component_codes", ())
        )

    legal_count = sum(
        bool(row["result"].get("legal_completion")) for row in recorded_rows
    )
    cell_rates = [
        float(row["score_rate"])
        for row in matchup_cells
        if row["score_rate"] is not None
    ]
    expected_trace_count = sum(
        int(result.get("heuristic_trace_counts", {}).get("a", 0))
        for result in result_by_job.values()
    )
    return {
        "report_version": HEURISTIC_DISCOVERY_REPORT_VERSION,
        "evaluation_id": execution.evaluation_id,
        "execution_fingerprint": execution.fingerprint,
        "plan_fingerprint": execution.plan_fingerprint,
        "randomness_contract": {
            "policy_seeds_controlled": True,
            "simulator_rng_controlled": False,
            "common_random_numbers": False,
            "interpretation": (
                "seat-balanced repetitions with uncontrolled CABT simulator RNG"
            ),
        },
        "health": {
            "scheduled_games": len(records),
            "recorded_games": len(recorded_rows),
            "legal_completions": legal_count,
            "legal_completion_rate": (
                legal_count / len(recorded_rows) if recorded_rows else None
            ),
            "completion_issue_counts": dict(sorted(issue_counts.items())),
        },
        "overall": _rate_block(records),
        "macro_score_rate": statistics.fmean(cell_rates) if cell_rates else None,
        "suites": suite_rows,
        "matchup_cells": matchup_cells,
        "candidate_decks": deck_rows,
        "reference_policies": opponent_rows,
        "candidate_seats": seat_rows,
        "candidate_telemetry": {
            "decisions": decisions,
            "invalid_selections": sum(
                int(row["invalid_selections"]) for row in telemetry_rows
            ),
            "callback_errors": sum(
                len(row["callback_errors"]) for row in telemetry_rows
            ),
            "fallback_count": sum(
                int(row["fallback_count"]) for row in telemetry_rows
            ),
            "attack_selection_count": sum(
                int(row["attack_selection_count"]) for row in telemetry_rows
            ),
            "mean_decision_seconds": (
                latency_total / latency_count if latency_count else None
            ),
        },
        "trace_contract": {
            "format": HEURISTIC_DISCOVERY_TRACE_FORMAT,
            "expected_selected_attempt_trace_count": expected_trace_count,
            "loaded_trace_count": len(traces),
            "complete": len(traces) == expected_trace_count,
            "category_counts_by_outcome": {
                outcome: {
                    category: trace_categories[(outcome, category)]
                    for category in (
                        "setup",
                        "resource",
                        "tactical",
                        "strategic",
                        "robustness",
                    )
                    if trace_categories[(outcome, category)]
                }
                for outcome in ("win", "draw", "loss", "None")
            },
            "decision_structure": {
                "multi_legal_choice_count": multi_choice_count,
                "multi_legal_choice_rate": (
                    multi_choice_count / trace_count if trace_count else None
                ),
                "fallback_candidate_selected_count": (
                    fallback_candidate_selected_count
                ),
                "fallback_candidate_selected_rate": (
                    fallback_candidate_selected_count / trace_count
                    if trace_count
                    else None
                ),
                "fallback_candidate_selected_with_alternatives_count": (
                    fallback_with_alternatives_count
                ),
                "fallback_candidate_selected_with_alternatives_rate": (
                    fallback_with_alternatives_count / multi_choice_count
                    if multi_choice_count
                    else None
                ),
                "selected_transition_unresolved_count": (
                    unresolved_transition_count
                ),
                "selected_transition_unresolved_rate": (
                    unresolved_transition_count / trace_count
                    if trace_count
                    else None
                ),
                "selected_assessment_confidence_mean": (
                    statistics.fmean(assessment_confidences)
                    if assessment_confidences
                    else None
                ),
                "selected_assessment_confidence_p50": _percentile(
                    assessment_confidences, 0.50
                ),
                "available_components": {
                    code: {
                        "count": count,
                        "rate": count / trace_count if trace_count else None,
                    }
                    for code, count in sorted(
                        available_component_counts.items()
                    )
                },
            },
        },
    }


def build_review_queue(
    execution: HeuristicDiscoveryExecution,
    selected_results: Mapping[str, Mapping[str, Any]],
    *,
    losses_per_cell: int = 10,
    wins_per_cell: int = 5,
) -> dict[str, Any]:
    grouped: dict[
        tuple[str, str, str, str],
        list[tuple[DiscoveryJob, Mapping[str, Any]]],
    ] = {}
    for item in execution.execution_jobs:
        result = selected_results.get(item.arena.job_id)
        if result is None or not result.get("legal_completion"):
            continue
        job = item.discovery
        key = (job.suite, job.candidate_deck, job.reference_policy, job.reference_deck)
        grouped.setdefault(key, []).append((job, result))
    queue: list[dict[str, Any]] = []
    def review_order(
        item: tuple[
            tuple[str, str, str, str],
            list[tuple[DiscoveryJob, Mapping[str, Any]]],
        ]
    ) -> tuple[float, tuple[str, str, str, str]]:
        key, rows = item
        outcomes = Counter(result.get("outcome_a") for _job, result in rows)
        score = (
            outcomes["win"] + 0.5 * outcomes["draw"]
        ) / len(rows)
        return score, key

    for key, rows in sorted(grouped.items(), key=review_order):
        ordered = sorted(
            rows,
            key=lambda item: (
                item[0].policy_seed,
                item[0].candidate_seat,
                item[0].job_id,
            ),
        )
        chosen = [
            *[item for item in ordered if item[1].get("outcome_a") == "loss"][
                :losses_per_cell
            ],
            *[item for item in ordered if item[1].get("outcome_a") == "win"][
                :wins_per_cell
            ],
        ]
        for job, result in chosen:
            queue.append(
                {
                    "discovery_job_id": job.job_id,
                    "arena_job_id": result["job_id"],
                    "suite": job.suite,
                    "candidate_deck": job.candidate_deck,
                    "reference_policy": job.reference_policy,
                    "reference_deck": job.reference_deck,
                    "policy_seed": job.policy_seed,
                    "candidate_seat": job.candidate_seat,
                    "outcome": result.get("outcome_a"),
                    "terminal_reason": result.get("terminal_reason"),
                    "step_count": result.get("step_count"),
                    "final_turn": result.get("final_turn"),
                    "trace_fingerprints": result.get(
                        "heuristic_trace_fingerprints", {}
                    ).get("a", []),
                    "review": {
                        "status": "unreviewed",
                        "first_materially_bad_decision_index": None,
                        "failure_category": None,
                        "judgment": None,
                        "notes": "",
                    },
                }
            )
    return {
        "version": "heuristic-review-queue.v1",
        "execution_fingerprint": execution.fingerprint,
        "selection": {
            "losses_per_matchup_cell": losses_per_cell,
            "wins_per_matchup_cell": wins_per_cell,
            "ordering": "policy_seed_then_candidate_seat",
        },
        "failure_categories": [
            "setup",
            "resource_management",
            "tactical",
            "strategic",
            "robustness",
        ],
        "items": queue,
    }


def render_discovery_markdown(report: Mapping[str, Any]) -> str:
    def rate(value: float | None) -> str:
        return "—" if value is None else f"{value:.3f}"

    health = report["health"]
    lines = [
        f"# Heuristic discovery report: {report['evaluation_id']}",
        "",
        f"{health['legal_completions']}/{health['recorded_games']} recorded "
        f"games completed legally; {health['scheduled_games']} scheduled.",
        "",
        "CABT simulator RNG is uncontrolled. Seat swaps and policy seeds are "
        "balanced labels, not common-random-number pairs.",
        "",
        f"Macro matchup-cell score rate: {rate(report['macro_score_rate'])}.",
        "",
        "## Suites",
        "",
        "| suite | scheduled | legal | W-D-L | score rate | win-rate 95% CI |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["suites"]:
        ci = row["win_rate_ci95"]
        lines.append(
            f"| {row['suite']} | {row['scheduled_games']} | {row['legal_games']} "
            f"| {row['wins']}-{row['draws']}-{row['losses']} "
            f"| {rate(row['score_rate'])} "
            f"| {'—' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} |"
        )
    lines += [
        "",
        "## Weakest matchup cells",
        "",
        "| suite | candidate deck | reference | n | W-D-L | score | steps p50 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    completed_cells = [
        row for row in report["matchup_cells"] if row["legal_games"]
    ]
    for row in completed_cells[:30]:
        lines.append(
            f"| {row['suite']} | {row['candidate_deck']} "
            f"| {row['reference_policy']} | {row['legal_games']} "
            f"| {row['wins']}-{row['draws']}-{row['losses']} "
            f"| {rate(row['score_rate'])} | {row['step_count_p50'] or '—'} |"
        )
    if not completed_cells:
        lines.append("| — | No completed matchup cells | — | 0 | — | — | — |")
    lines += [
        "",
        "## Candidate decks",
        "",
        "| candidate deck | n | W-D-L | score rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in report["candidate_decks"]:
        if row["legal_games"]:
            lines.append(
                f"| {row['candidate_deck']} | {row['legal_games']} "
                f"| {row['wins']}-{row['draws']}-{row['losses']} "
                f"| {rate(row['score_rate'])} |"
            )
    lines += [
        "",
        "## Reference policies",
        "",
        "| reference | n | W-D-L | candidate score rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in report["reference_policies"]:
        if row["legal_games"]:
            lines.append(
                f"| {row['reference_policy']} | {row['legal_games']} "
                f"| {row['wins']}-{row['draws']}-{row['losses']} "
                f"| {rate(row['score_rate'])} |"
            )
    lines += [
        "",
        "## Candidate seat split",
        "",
        "| seat | n | W-D-L | score rate |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in report["candidate_seats"]:
        if row["legal_games"]:
            lines.append(
                f"| {row['candidate_seat']} | {row['legal_games']} "
                f"| {row['wins']}-{row['draws']}-{row['losses']} "
                f"| {rate(row['score_rate'])} |"
            )
    terminal_reasons = report["overall"]["terminal_reason_counts"]
    lines += [
        "",
        "Observed terminal reasons: "
        + (
            ", ".join(
                f"{reason}={count}"
                for reason, count in terminal_reasons.items()
            )
            if terminal_reasons
            else "none available"
        )
        + ".",
    ]
    telemetry = report["candidate_telemetry"]
    traces = report["trace_contract"]
    structure = traces["decision_structure"]
    lines += [
        "",
        "## Candidate health and traces",
        "",
        f"Decisions: {telemetry['decisions']}; fallbacks: "
        f"{telemetry['fallback_count']}; invalid selections: "
        f"{telemetry['invalid_selections']}; callback errors: "
        f"{telemetry['callback_errors']}.",
        "",
        f"Loaded {traces['loaded_trace_count']}/"
        f"{traces['expected_selected_attempt_trace_count']} selected-attempt "
        f"decision traces (complete: {str(traces['complete']).lower()}).",
        "",
        "Among multi-choice decisions, the generated fallback candidate was "
        f"selected {structure['fallback_candidate_selected_with_alternatives_count']} "
        f"times ({rate(structure['fallback_candidate_selected_with_alternatives_rate'])}). "
        "This is a comparator diagnostic, not a runtime-fallback count.",
        "",
        "Selected-transition unresolved fields: "
        f"{structure['selected_transition_unresolved_count']} "
        f"({rate(structure['selected_transition_unresolved_rate'])}); mean selected "
        "assessment confidence: "
        f"{rate(structure['selected_assessment_confidence_mean'])}.",
        "",
        "Review `review_queue.json` in weakest-cell order. Mark the first "
        "materially bad decision and classify it as setup, resource management, "
        "tactical, strategic, or robustness. Specialist actions are evidence, "
        "not automatic ground truth.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "EXPECTED_SUITE_GAME_COUNTS",
    "HEURISTIC_DISCOVERY_EXECUTION_VERSION",
    "HEURISTIC_DISCOVERY_PLAN_VERSION",
    "HEURISTIC_DISCOVERY_REPORT_VERSION",
    "HEURISTIC_DISCOVERY_TRACE_FORMAT",
    "REPRESENTATIVE_SPECIALISTS",
    "SPECIALIST_NATIVE_DECKS",
    "DiscoveryJob",
    "ExecutionJob",
    "HeuristicDiscoveryError",
    "HeuristicDiscoveryExecution",
    "HeuristicDiscoveryPlan",
    "build_discovery_execution",
    "build_discovery_report",
    "build_review_queue",
    "iter_discovery_trace_rows",
    "load_discovery_traces",
    "load_heuristic_discovery_plan",
    "read_discovery_execution",
    "render_discovery_markdown",
    "write_discovery_execution",
]
