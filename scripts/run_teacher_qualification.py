"""Teacher qualification: paired-manifest comparison vs frozen v1 (addendum §4).

For each proposed teacher T, runs two arms under ONE evaluation manifest —
identical deck (the teacher's own), opponents, seats, seeds, runner:

    arm "teacher":     T plays its deck
    arm "v1_baseline": frozen v1 plays the SAME deck

and reports the teacher-minus-v1 stratified clean-win-rate delta
(opponent x seat strata, equal weights) with Newcombe CIs. Admission as a
label source requires the aggregate CI lower bound > 0.

Usage:
    python scripts/run_teacher_qualification.py \
        --teachers dragapult_ex mega_lucario_ex \
        --opponents mega_abomasnow_ex mega_lucario_ex \
        --games 25 --out outputs/research/teacher_qualification
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research.analysis.stats import Stratum, newcombe_diff_ci, stratified_delta
from research.stores.game_store import read_games


DOCKER_IMAGE = os.environ.get("POKEMON_CABT_DOCKER_IMAGE", "pokemon-cabt-dev:latest")


def _container_path(path: Path) -> str:
    """Host path -> /work path inside the container (paths outside ROOT are a bug)."""
    return f"/work/{Path(path).resolve().relative_to(ROOT)}"


def _run_battles(config_out: Path, arm_agent: str, teacher_deck: str, opponent: str,
                 seat: int, games: int, seed: int) -> None:
    args = [
        "scripts/run_battles.py",
        "--count", str(games),
        "--seed", str(seed),
        "--out", _container_path(config_out),
        "--no-html",
        "--trace-v2",
    ]
    deck = _container_path(Path(teacher_deck))
    if seat == 0:
        args += ["--p0-agent", arm_agent, "--p0-deck", deck, "--p1-agent", opponent]
    else:
        args += ["--p1-agent", arm_agent, "--p1-deck", deck, "--p0-agent", opponent]
    command = [
        "docker", "run", "--rm", "--platform", "linux/amd64",
        "-v", f"{ROOT}:/work", "-w", "/work", DOCKER_IMAGE, "python", *args,
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    if not (config_out / "games.jsonl").exists():
        raise RuntimeError(
            f"run produced no games.jsonl at {config_out}\n"
            f"stdout tail: {completed.stdout[-500:]}\nstderr tail: {completed.stderr[-500:]}"
        )


def _arm_counts(config_out: Path, seat: int) -> tuple[int, int]:
    """(clean wins for the arm seat, clean games) from games.jsonl."""
    wins = 0
    clean = 0
    me, them = f"p{seat}", f"p{1 - seat}"
    for game in read_games(config_out / "games.jsonl"):
        winner = game.get("winner")
        if winner in (me, them, "draw"):
            clean += 1
            if winner == me:
                wins += 1
    return wins, clean


def qualify_teacher(teacher: str, opponents: list[str], games: int, out_dir: Path,
                    seed: int) -> dict:
    teacher_deck = str(ROOT / "kaggle_agents" / teacher / "deck.csv")
    arms = {"teacher": teacher, "v1_baseline": "v1"}
    counts: dict[tuple[str, str, int], tuple[int, int]] = {}

    for arm_name, arm_agent in arms.items():
        for opponent in opponents:
            for seat in (0, 1):
                # Teacher prefix keeps run-dir basenames globally unique
                # (game_ids are derived from them).
                config_out = out_dir / teacher / f"{teacher}_{arm_name}_vs_{opponent}_seat{seat}"
                if not (config_out / "games.jsonl").exists():
                    _run_battles(config_out, arm_agent, teacher_deck, opponent, seat, games, seed)
                counts[(arm_name, opponent, seat)] = _arm_counts(config_out, seat)

    strata = []
    for opponent in opponents:
        for seat in (0, 1):
            teacher_wins, teacher_games = counts[("teacher", opponent, seat)]
            v1_wins, v1_games = counts[("v1_baseline", opponent, seat)]
            strata.append(
                Stratum(
                    name=f"{opponent}/seat{seat}",
                    weight=1.0,
                    candidate_wins=teacher_wins,
                    candidate_games=max(1, teacher_games),
                    baseline_wins=v1_wins,
                    baseline_games=max(1, v1_games),
                )
            )
    result = stratified_delta(strata)
    teacher_total = sum(counts[("teacher", o, s)][0] for o in opponents for s in (0, 1))
    teacher_clean = sum(counts[("teacher", o, s)][1] for o in opponents for s in (0, 1))
    v1_total = sum(counts[("v1_baseline", o, s)][0] for o in opponents for s in (0, 1))
    v1_clean = sum(counts[("v1_baseline", o, s)][1] for o in opponents for s in (0, 1))
    pooled = newcombe_diff_ci(teacher_total, max(1, teacher_clean), v1_total, max(1, v1_clean))

    report = {
        "teacher": teacher,
        "manifest": {
            "deck": teacher_deck,
            "opponents": opponents,
            "seats": [0, 1],
            "games_per_config": games,
            "seed": seed,
            "runner": DOCKER_IMAGE,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "counts": {
            f"{arm}|{opponent}|seat{seat}": counts[(arm, opponent, seat)]
            for (arm, opponent, seat) in counts
        },
        "teacher_clean_rate": teacher_total / max(1, teacher_clean),
        "v1_clean_rate": v1_total / max(1, v1_clean),
        "stratified_delta": {
            "delta": result.delta,
            "ci95": [result.low, result.high],
            "per_stratum": list(result.per_stratum),
        },
        "pooled_delta": {"delta": pooled[0], "ci95": [pooled[1], pooled[2]]},
        "admitted": result.low > 0,
        "admission_rule": "stratified delta CI lower bound > 0",
    }
    report_path = out_dir / teacher / "qualification_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", nargs="+", default=["dragapult_ex", "mega_lucario_ex"])
    parser.add_argument("--opponents", nargs="+", default=["mega_abomasnow_ex", "mega_lucario_ex"])
    parser.add_argument("--games", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "research" / "teacher_qualification")
    args = parser.parse_args()

    for teacher in args.teachers:
        report = qualify_teacher(teacher, args.opponents, args.games, args.out, args.seed)
        delta = report["stratified_delta"]
        print(
            f"{teacher}: teacher={report['teacher_clean_rate']:.3f} "
            f"v1={report['v1_clean_rate']:.3f} "
            f"delta={delta['delta']:+.3f} ci95=[{delta['ci95'][0]:+.3f}, {delta['ci95'][1]:+.3f}] "
            f"admitted={report['admitted']}"
        )


if __name__ == "__main__":
    main()
