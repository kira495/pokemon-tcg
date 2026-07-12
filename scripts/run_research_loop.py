from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from research import SCHEMA_VERSION
from research.analysis.promotion import (
    GATE_LOGIC_VERSION,
    PHASE_CONFIRMATION,
    PHASE_INTERIM,
    unified_gate,
)
from research.records.ledger import (
    VALIDATION_CONSULTATIONS_LEDGER,
    append_unique,
    canonical_content_hash,
    record_confirmation_attempt,
)
from research.records.provenance import (
    collect_provenance,
    evaluation_compat_hash_v2,
)
from research.runners.arena import run_schedule
from research.runners.matchmaker import expand_schedule, load_experiment
from research.stores.leaderboard_store import append_record, make_record
from research.stores.trace_store import write_json
from scripts.analyze_losses import analyze_run


LOCKED_TIER_OPPONENTS = frozenset({"iono"})
VALIDATION_TIER_AGENTS = frozenset({"dragapult_ex"})
LOCKED_TEST_LEDGER = ROOT / "research" / "records" / "locked_test_ledger.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the research AutoArena loop with the unified gate.")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--no-debug-policy", dest="debug_policy", action="store_false", default=True)
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=None,
        help="Prior run dir to compare against (manifest.json + games.jsonl).",
    )
    parser.add_argument(
        "--phase",
        choices=(PHASE_INTERIM, PHASE_CONFIRMATION),
        default=PHASE_INTERIM,
        help="Interim looks can never promote; promotion requires a confirmation "
        "run against a freshly rerun baseline with matching provenance.",
    )
    parser.add_argument(
        "--calibration-report",
        type=Path,
        default=None,
        help="Gate-calibration report (scripts/calibrate_promotion_gate.py); "
        "required for a promoted verdict.",
    )
    return parser.parse_args()


def _read_games(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "games.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _schedule_provenance(experiment: dict[str, Any], specs) -> dict[str, Any]:
    opponent_ids = sorted({spec.opponent_id for spec in specs if getattr(spec, "opponent_id", None)})
    deck_paths = sorted(
        {str(spec.p0_deck) for spec in specs if getattr(spec, "p0_deck", None)}
        | {str(spec.p1_deck) for spec in specs if getattr(spec, "p1_deck", None)}
    )
    return collect_provenance(ROOT, opponent_ids, deck_paths)


def _touched_opponents(manifest: dict[str, Any]) -> tuple[set[str], set[str]]:
    """(opponent ids, agent names) touched by this run's config + schedule."""
    config_opponents = (manifest.get("experiment_config") or {}).get("opponents", [])
    ids = {str(entry.get("id")) for entry in config_opponents if entry.get("id")}
    agents = {str(entry.get("agent")) for entry in config_opponents if entry.get("agent")}
    id_to_agent = {
        str(entry.get("id")): str(entry.get("agent"))
        for entry in config_opponents
        if entry.get("id") and entry.get("agent")
    }
    for item in manifest.get("schedule", []):
        opponent_id = item.get("opponent_id")
        if opponent_id:
            ids.add(str(opponent_id))
            if str(opponent_id) in id_to_agent:
                agents.add(id_to_agent[str(opponent_id)])
    return ids, agents


def _ledger_locked_consultation(manifest: dict[str, Any], gate: dict[str, Any]) -> None:
    """Every locked-tier consultation is recorded in the committed ledger."""
    ids, agents = _touched_opponents(manifest)
    touched = (ids | agents) & LOCKED_TIER_OPPONENTS
    if not touched:
        return
    entry = {
        "at": datetime.now().isoformat(timespec="seconds"),
        "run_id": manifest["run_id"],
        "locked_opponents": sorted(touched),
        "phase": gate.get("phase"),
        "decision": gate.get("decision"),
        "git_sha": manifest.get("git_sha"),
    }
    append_unique(LOCKED_TEST_LEDGER, entry, key_fields=("run_id",))


def _ledger_validation_consultation(manifest: dict[str, Any], gate: dict[str, Any]) -> None:
    """Every validation-tier (dragapult) consultation is visible on the record,
    so repeated use cannot become hidden model selection (ADR-0013 §8)."""
    _, agents = _touched_opponents(manifest)
    touched = agents & VALIDATION_TIER_AGENTS
    if not touched:
        return
    entry = {
        "at": datetime.now().isoformat(timespec="seconds"),
        "run_id": manifest["run_id"],
        "validation_agents": sorted(touched),
        "candidate_id": manifest.get("candidate_id"),
        "phase": gate.get("phase"),
        "decision": gate.get("decision"),
        "git_sha": manifest.get("git_sha"),
    }
    append_unique(VALIDATION_CONSULTATIONS_LEDGER, entry, key_fields=("run_id",))


def _ledger_confirmation_attempt(
    manifest: dict[str, Any],
    gate: dict[str, Any],
    calibration: dict[str, Any] | None,
    baseline_run: Path | None,
) -> None:
    """Every confirmation verdict is a record (promoted / rejected /
    inconclusive) — confirmation_attempts.jsonl is authoritative;
    promotions.jsonl is the materialized promoted subset (ADR-0013 §8)."""
    bundle = (manifest.get("experiment_config") or {}).get("candidate_bundle") or {}
    compat = gate.get("compat") or {}
    entry = {
        "at": datetime.now().isoformat(timespec="seconds"),
        "run_id": manifest["run_id"],
        "phase": gate.get("phase"),
        "decision": gate.get("decision"),
        "reason": gate.get("reason"),
        "gate_logic_version": gate.get("gate_logic_version"),
        "candidate_id": manifest.get("candidate_id"),
        "candidate_agent": manifest.get("candidate_agent"),
        "baseline_run": str(baseline_run) if baseline_run else None,
        "candidate_compat_hash_v2": manifest.get("compat_hash_v2"),
        "baseline_compat_hash_v2": compat.get("baseline_compat_hash_v2"),
        "calibration_sha256": canonical_content_hash(calibration) if calibration else None,
        "gate_result_sha256": canonical_content_hash(gate),
        "git_sha": manifest.get("git_sha"),
        # Candidate-bundle provenance (populated from Step 6 onward; null
        # until a frozen candidate bundle exists).
        "holdout_ledger_ref": bundle.get("holdout_ledger_ref"),
        "intended_context_prereg_sha256": bundle.get("intended_context_prereg_sha256"),
        "fingerprint_schema_version": bundle.get("fingerprint_schema_version"),
        "primary_opponent_set_hash": bundle.get("primary_opponent_set_hash"),
    }
    record_confirmation_attempt(entry)


def main() -> None:
    args = parse_args()
    started_at = datetime.now().isoformat(timespec="seconds")
    experiment = load_experiment(args.experiment)
    run_id = _run_id(experiment)
    run_dir = args.out or (ROOT / "outputs" / "research" / run_id)
    candidate = experiment.get("candidate") or {}
    candidate_agent = str(candidate.get("agent") or "v1")
    candidate_id = str(candidate.get("id") or candidate_agent)
    specs = expand_schedule(experiment, root=ROOT, max_games=args.max_games)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "experiment": str(args.experiment),
        "experiment_config": experiment,
        "candidate_id": candidate_id,
        "candidate_agent": candidate_agent,
        "git_sha": _git_sha(),
        "started_at": started_at,
        "max_games": args.max_games,
        "schedule": [spec.to_dict() for spec in specs],
        "provenance": _schedule_provenance(experiment, specs),
    }
    manifest["compat_hash_v2"] = evaluation_compat_hash_v2(manifest)
    write_json(run_dir / "manifest.json", manifest)

    run_schedule(specs, run_dir=run_dir, debug_policy=args.debug_policy)
    analysis = analyze_run(
        run_dir,
        out_dir=run_dir,
        candidate_agent=candidate_agent,
        policy_id=candidate_id,
    )
    metrics = analysis["metrics"]

    baseline_games, compat = _load_baseline(args.baseline_run, manifest, args.phase)
    calibration = (
        json.loads(args.calibration_report.read_text(encoding="utf-8"))
        if args.calibration_report
        else None
    )
    gate = unified_gate(
        metrics,
        _read_games(run_dir),
        baseline_games,
        phase=args.phase,
        calibration=calibration,
        compat=compat,
    )
    write_json(run_dir / "gate_result.json", gate)
    _ledger_locked_consultation(manifest, gate)
    _ledger_validation_consultation(manifest, gate)
    if args.phase == PHASE_CONFIRMATION:
        _ledger_confirmation_attempt(manifest, gate, calibration, args.baseline_run)
    manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    manifest["metrics_path"] = str(run_dir / "metrics.json")
    manifest["gate_result"] = gate
    write_json(run_dir / "manifest.json", manifest)
    metrics_with_gate = dict(metrics)
    metrics_with_gate["gate"] = gate
    append_record(
        ROOT / "outputs" / "research" / "leaderboard.jsonl",
        make_record(
            run_id=run_dir.name,
            candidate_id=candidate_id,
            gate_result=gate["decision"],
            metrics=metrics_with_gate,
            artifact_dir=run_dir,
            failure_reason=gate.get("reason"),
        ),
    )

    print(f"wrote research run: {run_dir}")
    print(f"games: {metrics['scheduled_games']}")
    print(f"gate [{gate['phase']}/{GATE_LOGIC_VERSION}]: {gate['decision']} ({gate.get('reason')})")
    print(f"metrics: {run_dir / 'metrics.json'}")


def _run_id(experiment: dict[str, Any]) -> str:
    base = str(experiment.get("experiment_id") or "research")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{base}_{stamp}"


def _git_sha() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.stdout.strip() or None if completed.returncode == 0 else None


def _load_baseline(
    baseline_run: Path | None,
    manifest: dict[str, Any],
    phase: str,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Load baseline game records with compat enforcement (addendum §7 + A9).

    * confirmation phase: compat_hash_v2 must match exactly — a promotion is
      only valid against a freshly rerun baseline with identical provenance.
    * interim phase: v2 match preferred; a legacy baseline (no provenance) is
      allowed but recorded as such — it can never support a promotion.
    """
    if baseline_run is None:
        return None, None
    baseline_manifest = json.loads((baseline_run / "manifest.json").read_text(encoding="utf-8"))
    candidate_v2 = manifest.get("compat_hash_v2")
    baseline_v2 = evaluation_compat_hash_v2(baseline_manifest)
    compat: dict[str, Any] = {
        "baseline_run": str(baseline_run),
        "candidate_compat_hash_v2": candidate_v2,
        "baseline_compat_hash_v2": baseline_v2,
    }
    if baseline_v2 is not None and candidate_v2 is not None:
        if baseline_v2 != candidate_v2:
            raise SystemExit(
                f"baseline {baseline_run} is not comparable: compat_hash_v2 "
                f"{baseline_v2} != {candidate_v2} (card DB, decks, opponents, "
                f"docker image, seeds, seats, and schedule must all match)"
            )
        compat["level"] = "v2"
    else:
        if phase == PHASE_CONFIRMATION:
            raise SystemExit(
                f"baseline {baseline_run} lacks provenance (pre-R2 run): legacy "
                f"baselines support interim comparisons only — rerun the baseline "
                f"under the current loop for a confirmation run"
            )
        compat["level"] = "legacy_v1"
    return _read_games(baseline_run), compat


if __name__ == "__main__":
    main()
