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
from research.analysis.regression_report import compare_metrics, evaluation_compat_hash
from research.runners.arena import run_schedule
from research.runners.matchmaker import expand_schedule, load_experiment
from research.stores.leaderboard_store import append_record, make_record
from research.stores.trace_store import write_json
from scripts.analyze_losses import analyze_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the research AutoArena MVP.")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--no-debug-policy", dest="debug_policy", action="store_false", default=True)
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=None,
        help="Prior run dir to compare against (must have manifest.json + metrics.json "
        "with a matching evaluation compat hash).",
    )
    return parser.parse_args()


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
    }
    write_json(run_dir / "manifest.json", manifest)

    run_schedule(specs, run_dir=run_dir, debug_policy=args.debug_policy)
    analysis = analyze_run(
        run_dir,
        out_dir=run_dir,
        candidate_agent=candidate_agent,
        policy_id=candidate_id,
    )
    metrics = analysis["metrics"]
    baseline = _load_baseline(args.baseline_run, manifest)
    gate = _basic_gate(metrics, baseline)
    write_json(run_dir / "gate_result.json", gate)
    manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    manifest["metrics_path"] = str(run_dir / "metrics.json")
    manifest["gate_result"] = gate
    write_json(run_dir / "manifest.json", manifest)
    append_record(
        ROOT / "outputs" / "research" / "leaderboard.jsonl",
        make_record(
            run_id=run_dir.name,
            candidate_id=candidate_id,
            gate_result=gate["decision"],
            metrics=metrics,
            artifact_dir=run_dir,
            failure_reason=gate.get("reason"),
        ),
    )

    print(f"wrote research run: {run_dir}")
    print(f"games: {metrics['scheduled_games']}")
    print(f"gate: {gate['decision']} ({gate.get('reason')})")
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


def _load_baseline(baseline_run: Path | None, manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Load baseline metrics; hard-fail on evaluation-manifest mismatch (addendum §7)."""
    if baseline_run is None:
        return None
    baseline_manifest = json.loads((baseline_run / "manifest.json").read_text(encoding="utf-8"))
    candidate_hash = evaluation_compat_hash(manifest)
    baseline_hash = evaluation_compat_hash(baseline_manifest)
    if candidate_hash != baseline_hash:
        raise SystemExit(
            f"baseline {baseline_run} is not comparable: evaluation compat hash "
            f"{baseline_hash} != {candidate_hash} (opponents/decks/seeds/seats must match)"
        )
    metrics = json.loads((baseline_run / "metrics.json").read_text(encoding="utf-8"))
    metrics["_baseline_run"] = str(baseline_run)
    metrics["_compat_hash"] = baseline_hash
    return metrics


def _basic_gate(metrics: dict[str, Any], baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    """Safety gates, then a CI-based baseline comparison when one is supplied.

    Verdicts: rejected (safety or CI-worse), promoted_signal (CI lower bound
    > 0 — the full intersection-union promotion test with per-stratum
    non-inferiority margins arrives with the first learned candidate),
    inconclusive (CI spans 0 or no baseline).
    """
    if metrics.get("runner_error_rate"):
        return {
            "schema_version": SCHEMA_VERSION,
            "decision": "rejected",
            "reason": "runner_error_rate_nonzero",
        }
    if metrics.get("our_error_rate"):
        return {
            "schema_version": SCHEMA_VERSION,
            "decision": "rejected",
            "reason": "our_error_rate_nonzero",
        }
    if metrics.get("unknown_result_rate") and metrics["unknown_result_rate"] > 0.2:
        return {
            "schema_version": SCHEMA_VERSION,
            "decision": "rejected",
            "reason": "unknown_result_rate_too_high",
        }

    comparison = compare_metrics(metrics, baseline)
    if comparison["status"] == "no_baseline":
        if metrics.get("clean_win_rate") and metrics["clean_win_rate"] > 0:
            return {
                "schema_version": SCHEMA_VERSION,
                "decision": "inconclusive",
                "reason": "no_baseline_comparison",
                "comparison": comparison,
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "decision": "rejected",
            "reason": "no_clean_wins",
            "comparison": comparison,
        }

    ci_block = comparison.get("clean_win_rate_over_clean_games")
    if ci_block is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "decision": "inconclusive",
            "reason": "baseline_comparison_lacks_counts",
            "comparison": comparison,
        }
    low, high = ci_block["ci95"]
    if low > 0:
        decision, reason = "promoted_signal", "ci_lower_bound_above_zero"
    elif high < 0:
        decision, reason = "rejected", "ci_upper_bound_below_zero"
    else:
        decision, reason = "inconclusive", "ci_spans_zero"
    return {
        "schema_version": SCHEMA_VERSION,
        "decision": decision,
        "reason": reason,
        "baseline_run": baseline.get("_baseline_run") if baseline else None,
        "compat_hash": baseline.get("_compat_hash") if baseline else None,
        "comparison": comparison,
    }


if __name__ == "__main__":
    main()
