"""Research arena wrapper around the existing low-level evaluator."""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from research import SCHEMA_VERSION
from research.runners.matchmaker import MatchSpec


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
PYTHON_ENV_VAR = "POKEMON_CABT_PYTHON"
RUNNER_ENV_VAR = "POKEMON_CABT_RUNNER"
DOCKER_IMAGE_ENV_VAR = "POKEMON_CABT_DOCKER_IMAGE"
DEFAULT_DOCKER_IMAGE = "pokemon-cabt-dev"


def run_schedule(
    specs: list[MatchSpec],
    *,
    run_dir: Path,
    debug_policy: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        rows.append(run_one_match(spec, run_dir=run_dir, debug_policy=debug_policy))
    write_combined_summary(run_dir, rows)
    return rows


def run_one_match(
    spec: MatchSpec,
    *,
    run_dir: Path,
    debug_policy: bool = True,
) -> dict[str, Any]:
    game_dir = run_dir / "games" / spec.game_id
    game_dir.mkdir(parents=True, exist_ok=True)
    cmd = _run_battles_command(spec, game_dir=game_dir, debug_policy=debug_policy)

    completed = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=False)
    (game_dir / "arena_command.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "command": cmd,
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    row = _read_first_battle_row(game_dir)
    row.update(
        {
            "schema_version": SCHEMA_VERSION,
            "game_id": spec.game_id,
            "game_dir": str(Path("games") / spec.game_id),
            "seed": spec.seed,
            "candidate_id": spec.candidate_id,
            "opponent_id": spec.opponent_id,
            "candidate_deck_id": spec.candidate_deck_id,
            "candidate_deck_bucket": spec.candidate_deck_bucket,
            "candidate_deck_tags": list(spec.candidate_deck_tags),
            "candidate_player_index": spec.candidate_player_index,
            "opponent_player_index": spec.opponent_player_index,
            "arena_returncode": completed.returncode,
        }
    )
    if completed.returncode != 0 and not row.get("error"):
        row["error"] = f"run_battles exited {completed.returncode}"
        row["winner"] = "error"
        row["winner_reason"] = "runner_error"
        row["statuses"] = ["ERROR", "ERROR"]
        row["rewards"] = []
    return row


def write_combined_summary(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    counts = Counter(row.get("winner", "unknown") for row in rows)
    reason_counts = Counter(row.get("winner_reason", "unknown_unclear") for row in rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "battle_count": len(rows),
        "wins": dict(sorted(counts.items())),
        "winner_reasons": dict(sorted(reason_counts.items())),
        "battles": rows,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    fieldnames = [
        "game_id",
        "battle",
        "candidate_player_index",
        "opponent_player_index",
        "candidate_deck_id",
        "candidate_deck_bucket",
        "candidate_deck_tags",
        "winner",
        "winner_reason",
        "steps",
        "duration_seconds",
        "p0_agent",
        "p1_agent",
        "p0_deck_source",
        "p1_deck_source",
        "statuses",
        "rewards",
        "error",
    ]
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "game_id": row.get("game_id"),
                    "battle": row.get("battle"),
                    "candidate_player_index": row.get("candidate_player_index"),
                    "opponent_player_index": row.get("opponent_player_index"),
                    "candidate_deck_id": row.get("candidate_deck_id"),
                    "candidate_deck_bucket": row.get("candidate_deck_bucket"),
                    "candidate_deck_tags": json.dumps(row.get("candidate_deck_tags")),
                    "winner": row.get("winner"),
                    "winner_reason": row.get("winner_reason"),
                    "steps": row.get("steps"),
                    "duration_seconds": row.get("duration_seconds"),
                    "p0_agent": (row.get("agents") or {}).get("p0"),
                    "p1_agent": (row.get("agents") or {}).get("p1"),
                    "p0_deck_source": (row.get("deck_sources") or {}).get("p0"),
                    "p1_deck_source": (row.get("deck_sources") or {}).get("p1"),
                    "statuses": json.dumps(row.get("statuses")),
                    "rewards": json.dumps(row.get("rewards")),
                    "error": row.get("error"),
                }
            )


def _read_first_battle_row(game_dir: Path) -> dict[str, Any]:
    summary_path = game_dir / "summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        battles = data.get("battles") or []
        if battles:
            return dict(battles[0])
    return {
        "battle": 1,
        "agents": {"p0": None, "p1": None},
        "deck_sources": {"p0": None, "p1": None},
        "deck_files": {"p0": None, "p1": None},
        "duration_seconds": None,
        "steps": 0,
        "rewards": [],
        "statuses": ["ERROR", "ERROR"],
        "winner": "error",
        "winner_reason": "runner_error",
        "error": "missing run_battles summary",
    }


def _run_battles_command(
    spec: MatchSpec,
    *,
    game_dir: Path,
    debug_policy: bool,
) -> list[str]:
    runner = _runner_kind()
    args = _run_battles_args(
        spec,
        out_dir=game_dir,
        debug_policy=debug_policy,
        container_paths=runner == "docker",
    )
    if runner == "docker":
        return [
            "docker",
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "-v",
            f"{ROOT}:/work",
            "-w",
            "/work",
            os.environ.get(DOCKER_IMAGE_ENV_VAR, DEFAULT_DOCKER_IMAGE),
            "python",
            *args,
        ]
    return [str(_python_for_run_battles()), *args]


def _run_battles_args(
    spec: MatchSpec,
    *,
    out_dir: Path,
    debug_policy: bool,
    container_paths: bool,
) -> list[str]:
    args = [
        _path_for_runtime(ROOT / "scripts" / "run_battles.py", container_paths=container_paths),
        "--count",
        "1",
        "--seed",
        str(spec.seed),
        "--out",
        _path_for_runtime(out_dir, container_paths=container_paths),
        "--p0-agent",
        spec.p0_agent,
        "--p1-agent",
        spec.p1_agent,
        "--no-html",
    ]
    if spec.p0_deck:
        args.extend(["--p0-deck", _path_for_runtime(Path(spec.p0_deck), container_paths=container_paths)])
    if spec.p1_deck:
        args.extend(["--p1-deck", _path_for_runtime(Path(spec.p1_deck), container_paths=container_paths)])
    if debug_policy:
        args.append("--debug-policy")
    return args


def _runner_kind() -> str:
    requested = os.environ.get(RUNNER_ENV_VAR, "auto").strip().lower()
    if requested in {"local", "docker"}:
        return requested
    if requested not in {"", "auto"}:
        raise ValueError(f"{RUNNER_ENV_VAR} must be 'auto', 'local', or 'docker'")
    return "local" if platform.system() == "Linux" else "docker"


def _path_for_runtime(path: Path, *, container_paths: bool) -> str:
    if not container_paths:
        return str(path)
    resolved = path if path.is_absolute() else ROOT / path
    try:
        relative = resolved.resolve().relative_to(ROOT)
    except ValueError:
        return str(path)
    return str(Path("/work") / relative)


def _python_for_run_battles() -> Path:
    explicit = os.environ.get(PYTHON_ENV_VAR)
    if explicit:
        return Path(explicit)
    if _interpreter_has_kaggle_environments(DEFAULT_VENV_PYTHON):
        return DEFAULT_VENV_PYTHON
    return Path(sys.executable)


def _interpreter_has_kaggle_environments(python_path: Path) -> bool:
    if not python_path.exists():
        return False
    completed = subprocess.run(
        [
            str(python_path),
            "-c",
            "import importlib.util; raise SystemExit(0 if importlib.util.find_spec('kaggle_environments') else 1)",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.returncode == 0


__all__ = ["run_one_match", "run_schedule", "write_combined_summary"]
