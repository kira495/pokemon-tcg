from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from research.analysis.decision_miner import mine_suspicious_decisions, write_suspicious_csv
from research.analysis.loss_taxonomy import label_games
from research.analysis.matchup_report import build_metrics
from research.stores.trace_store import load_run, write_json, write_jsonl


def analyze_run(
    run_path: Path,
    *,
    out_dir: Path | None = None,
    candidate_agent: str = "v1",
    policy_id: str | None = None,
    decision_limit: int = 20,
) -> dict[str, Any]:
    data = load_run(run_path, candidate_agent=candidate_agent, policy_id=policy_id)
    labels = label_games(data.games, data.decisions)
    metrics = build_metrics(data.run_id, list(data.games), list(data.decisions), labels)
    suspicious = mine_suspicious_decisions(
        list(data.games),
        list(data.decisions),
        labels,
        limit=decision_limit,
    )

    destination = out_dir or default_analysis_dir(run_path)
    reports_dir = destination / "reports"
    traces_dir = destination / "traces"
    write_json(destination / "metrics.json", metrics)
    write_json(destination / "summary.json", _analysis_summary(data, metrics, suspicious))
    write_jsonl(destination / "games.jsonl", [game.to_dict() for game in data.games])
    write_jsonl(traces_dir / "decisions.jsonl", [decision.to_dict() for decision in data.decisions])
    write_json(reports_dir / "loss_taxonomy.json", [label.to_dict() for label in labels])
    write_suspicious_csv(reports_dir / "suspicious_decisions.csv", suspicious)
    _write_diagnostic_report(reports_dir / "diagnostic_report.md", data, metrics, labels, suspicious)
    return {
        "out_dir": destination,
        "metrics": metrics,
        "suspicious_count": len(suspicious),
        "trace_count": len(data.decisions),
    }


def default_analysis_dir(run_path: Path) -> Path:
    return ROOT / "outputs" / "research" / "analysis" / run_path.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze losses and suspicious policy decisions for a CABT eval run.")
    parser.add_argument("--run", type=Path, required=True, help="Path to an outputs/evals or outputs/research run directory.")
    parser.add_argument("--out", type=Path, default=None, help="Analysis output directory.")
    parser.add_argument("--candidate-agent", default="v1")
    parser.add_argument("--policy-id", default=None)
    parser.add_argument("--decision-limit", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze_run(
        args.run,
        out_dir=args.out,
        candidate_agent=args.candidate_agent,
        policy_id=args.policy_id,
        decision_limit=args.decision_limit,
    )
    print(f"wrote analysis: {result['out_dir']}")
    print(f"games: {result['metrics']['scheduled_games']}")
    print(f"clean_win_rate: {result['metrics']['clean_win_rate']}")
    if result["trace_count"]:
        print(f"suspicious decisions: {result['suspicious_count']}")
    else:
        print("decision mining skipped: no policy JSONL traces found")


def _analysis_summary(data: Any, metrics: dict[str, Any], suspicious: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": metrics["schema_version"],
        "run_id": data.run_id,
        "source_run": str(data.run_path),
        "game_count": len(data.games),
        "decision_trace_count": len(data.decisions),
        "decision_mining": "completed" if data.decisions else "skipped_no_policy_traces",
        "suspicious_decision_count": len(suspicious),
        "candidate_results": metrics.get("candidate_results", {}),
    }


def _write_diagnostic_report(
    path: Path,
    data: Any,
    metrics: dict[str, Any],
    labels: list[Any],
    suspicious: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    label_counts = Counter(label.label for label in labels)
    lines = [
        f"# Diagnostic Report: {data.run_id}",
        "",
        f"- schema_version: {metrics['schema_version']}",
        f"- source_run: {data.run_path}",
        f"- games: {len(data.games)}",
        f"- decision_traces: {len(data.decisions)}",
        f"- clean_win_rate: {metrics['clean_win_rate']}",
        f"- our_error_rate: {metrics['our_error_rate']}",
        f"- opponent_error_rate: {metrics['opponent_error_rate']}",
        f"- unknown_result_rate: {metrics['unknown_result_rate']}",
        "",
        "## Matchups",
        "",
    ]
    for matchup in metrics.get("matchups", []):
        lines.append(
            f"- {matchup['opponent']}: games={matchup['games']} "
            f"clean_win_rate={matchup['clean_win_rate']} "
            f"our_error_rate={matchup['our_error_rate']} "
            f"unknown_result_rate={matchup['unknown_result_rate']}"
        )
    lines.extend(
        [
            "",
            "## Heuristic Suspect Labels",
            "",
            "These labels are investigation hints, not causal proof.",
            "",
        ]
    )
    if labels:
        for label in sorted(labels, key=lambda item: (item.label, item.game_id, item.decision_index or -1)):
            lines.append(
                f"- game={label.game_id} suspected={label.label} "
                f"confidence={label.confidence} reason={label.reason}"
            )
        lines.extend(["", "Suspect label counts:", ""])
        for label, count in sorted(label_counts.items()):
            lines.append(f"- suspected={label} count={count}")
    else:
        lines.append("- none")
    lines.extend(["", "## Decision Mining", ""])
    if not data.decisions:
        lines.append("Decision mining skipped because no policy JSONL traces were found.")
    elif suspicious:
        for row in suspicious[:20]:
            lines.append(
                f"- game={row['game_id']} decision={row['decision_index']} "
                f"suspected={row['suspected_label']} "
                f"confidence={row['suspect_confidence']} "
                f"score={row['suspicion_score']} "
                f"chosen={row['chosen_action']}"
            )
    else:
        lines.append("No suspicious decisions met the current heuristic threshold.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
