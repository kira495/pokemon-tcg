"""Decision-complete failure classification (ADR-0013 §2–3).

Classifies every scheduled game into exactly one category from the recorded
wire evidence (statuses + rewards + runner metadata), aggregates rates per
opponent×seat stratum, and — when replays are on disk — attributes opponent
crashes to their source by replaying the opponent's final recorded
observation through its agent function.

Categories:

* ``clean`` — reward-decided (win/loss/draw).
* ``opponent_error_win`` — VERIFIED wire pattern: opponent status in
  {ERROR, INVALID, TIMEOUT}, candidate DONE, candidate reward == 1,
  opponent reward None. Kaggle scores this a candidate win (ADR-0013 §1).
* ``candidate_agent_error`` — the candidate's own status is an error status.
* ``infrastructure_invalid`` — runner/container failures and any residue
  that cannot be verified (missing statuses, unverifiable pattern). Excluded
  symmetrically from strength comparisons; >10% in any stratum voids the
  verdict (``evaluation_invalid_rate_exceeded``).
"""

from __future__ import annotations

import json
import sys
import traceback
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


ERROR_STATUSES = frozenset({"ERROR", "INVALID", "TIMEOUT"})

CATEGORY_CLEAN = "clean"
CATEGORY_OPPONENT_ERROR_WIN = "opponent_error_win"
CATEGORY_CANDIDATE_AGENT_ERROR = "candidate_agent_error"
CATEGORY_INFRASTRUCTURE_INVALID = "infrastructure_invalid"

MAX_INFRASTRUCTURE_INVALID_RATE = 0.10


def _seat_value(values: Sequence[Any] | None, index: int) -> Any:
    if not isinstance(values, (list, tuple)) or index >= len(values):
        return None
    return values[index]


def verified_opponent_error_win(game: Mapping[str, Any]) -> bool:
    """The exact wire pattern verified against kaggle_environments source.

    Anything short of the full pattern is NOT an opponent-error win — it
    falls through to ``infrastructure_invalid`` (unattributed residue).
    """
    candidate_index = game.get("candidate_player_index")
    if candidate_index is None:
        return False
    candidate_index = int(candidate_index)
    opponent_index = 1 - candidate_index
    statuses = game.get("statuses")
    rewards = game.get("rewards")
    return (
        _seat_value(statuses, opponent_index) in ERROR_STATUSES
        and _seat_value(statuses, candidate_index) == "DONE"
        and _seat_value(rewards, candidate_index) == 1
        and _seat_value(rewards, opponent_index) is None
    )


def classify_game(game: Mapping[str, Any]) -> dict[str, str]:
    """One category per game, from recorded wire evidence only."""
    candidate_index = game.get("candidate_player_index")
    statuses = game.get("statuses")

    if (
        game.get("winner_reason") == "runner_error"
        or game.get("winner") == "error"
        or game.get("error")
    ):
        return {
            "category": CATEGORY_INFRASTRUCTURE_INVALID,
            "detail": "runner_error",
        }
    if candidate_index is None:
        return {
            "category": CATEGORY_INFRASTRUCTURE_INVALID,
            "detail": "missing_candidate_seat",
        }
    candidate_index = int(candidate_index)
    candidate_status = _seat_value(statuses, candidate_index)

    if candidate_status in ERROR_STATUSES:
        return {
            "category": CATEGORY_CANDIDATE_AGENT_ERROR,
            "detail": f"candidate_status_{str(candidate_status).lower()}",
        }
    if game.get("candidate_result") == "our_error":
        # Legacy rows without statuses: trust the loader's classification.
        return {
            "category": CATEGORY_CANDIDATE_AGENT_ERROR,
            "detail": "candidate_result_our_error",
        }
    if verified_opponent_error_win(game):
        return {
            "category": CATEGORY_OPPONENT_ERROR_WIN,
            "detail": "verified_wire_pattern",
        }
    if game.get("candidate_result") in ("clean_win", "clean_loss", "draw"):
        return {"category": CATEGORY_CLEAN, "detail": str(game.get("candidate_result"))}

    rewards = game.get("rewards")
    candidate_reward = _seat_value(rewards, candidate_index)
    opponent_reward = _seat_value(rewards, 1 - candidate_index)
    if isinstance(candidate_reward, (int, float)) and isinstance(opponent_reward, (int, float)):
        return {"category": CATEGORY_CLEAN, "detail": "reward_decided"}
    return {
        "category": CATEGORY_INFRASTRUCTURE_INVALID,
        "detail": "unattributed_residue",
    }


def stratum_key(game: Mapping[str, Any]) -> str | None:
    opponent = (
        game.get("opponent_id") or game.get("opponent") or game.get("opponent_agent")
    )
    seat = game.get("candidate_player_index")
    if opponent is None or seat is None:
        return None
    return f"{opponent}/seat{seat}"


def aggregate_by_stratum(games: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    table: dict[str, Counter] = {}
    for game in games:
        key = stratum_key(game) or "unknown/seat?"
        counts = table.setdefault(key, Counter())
        counts["scheduled"] += 1
        counts[classify_game(game)["category"]] += 1
    report: dict[str, dict[str, Any]] = {}
    for key, counts in sorted(table.items()):
        scheduled = counts["scheduled"]
        invalid = counts[CATEGORY_INFRASTRUCTURE_INVALID]
        report[key] = {
            "scheduled": scheduled,
            CATEGORY_CLEAN: counts[CATEGORY_CLEAN],
            CATEGORY_OPPONENT_ERROR_WIN: counts[CATEGORY_OPPONENT_ERROR_WIN],
            CATEGORY_CANDIDATE_AGENT_ERROR: counts[CATEGORY_CANDIDATE_AGENT_ERROR],
            CATEGORY_INFRASTRUCTURE_INVALID: invalid,
            "infrastructure_invalid_rate": round(invalid / scheduled, 6) if scheduled else None,
        }
    return report


def infrastructure_invalid_rates(
    games: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    return {
        key: row["infrastructure_invalid_rate"]
        for key, row in aggregate_by_stratum(games).items()
        if row["infrastructure_invalid_rate"] is not None
    }


# -- replay-based crash attribution -------------------------------------------


def last_active_observation(replay: Mapping[str, Any], seat: int) -> dict[str, Any] | None:
    steps = replay.get("steps") or []
    for i in range(len(steps) - 1, -1, -1):
        cell = steps[i][seat]
        if cell.get("status") == "ACTIVE":
            return cell.get("observation")
    return None


def attribute_crash_from_replay(
    battle_dir: str | Path,
    opponent_agent: str,
    opponent_seat: int,
) -> dict[str, Any]:
    """Replay the opponent's final recorded observation through its agent.

    The reference agents are deterministic per observation, so a crash on the
    recorded observation is a faithful reproduction. The deepest project
    frame names the origin: ``kaggle_agents/`` -> agent code, ``cg/api.py``
    -> shim. No crash on replay means the historical error is not locally
    attributable (``no_repro``).
    """
    battle_dir = Path(battle_dir)
    replay_path = battle_dir / "replay.json"
    if not replay_path.exists():
        return {"origin": "no_replay"}
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    observation = last_active_observation(replay, opponent_seat)
    if observation is None:
        return {"origin": "no_active_obs"}

    from kaggle_agents.registry import load_agent

    _, agent_fn = load_agent(opponent_agent)
    try:
        agent_fn(observation)
    except Exception as exc:  # noqa: BLE001 — the exception IS the evidence
        origin = "unclassified"
        frame = None
        for tb_frame in reversed(traceback.extract_tb(sys.exc_info()[2])):
            if "kaggle_agents/" in tb_frame.filename:
                origin, frame = "agent_code", tb_frame
                break
            if "/cg/api.py" in tb_frame.filename:
                origin, frame = "shim", tb_frame
                break
        return {
            "origin": origin,
            "exception": type(exc).__name__,
            "message": str(exc),
            "frame": f"{Path(frame.filename).name}:{frame.lineno}" if frame else None,
        }
    return {"origin": "no_repro"}


# -- run loading ---------------------------------------------------------------


def load_games_from_run(
    run_dir: str | Path,
    *,
    candidate_agent: str | None = None,
) -> list[dict[str, Any]]:
    """Game rows from either run layout.

    * research-loop analysis runs: ``games.jsonl`` of GameRecord dicts
      (statuses/rewards/candidate seat already present);
    * run_battles subruns: ``battle_*/meta.json`` rows, candidate seat
      resolved from ``candidate_agent`` against the per-battle agents map.
    """
    run_dir = Path(run_dir)
    games_path = run_dir / "games.jsonl"
    if games_path.exists():
        rows = [
            json.loads(line)
            for line in games_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if rows and "candidate_player_index" in rows[0]:
            return rows

    games: list[dict[str, Any]] = []
    for meta_path in sorted(run_dir.glob("battle_*/meta.json")):
        row = json.loads(meta_path.read_text(encoding="utf-8"))
        agents = row.get("agents") or {}
        if candidate_agent is None:
            raise ValueError(
                f"{run_dir} is a run_battles layout: pass candidate_agent to "
                f"resolve seats (agents were {agents})"
            )
        if agents.get("p0") == candidate_agent:
            seat = 0
        elif agents.get("p1") == candidate_agent:
            seat = 1
        else:
            raise ValueError(
                f"candidate agent {candidate_agent!r} not found in {agents} "
                f"({meta_path})"
            )
        row["candidate_player_index"] = seat
        row["opponent_player_index"] = 1 - seat
        row["opponent_id"] = agents.get(f"p{1 - seat}")
        row["battle_dir"] = str(meta_path.parent)
        games.append(row)
    if not games:
        raise ValueError(f"no games found under {run_dir}")
    return games


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Classify and aggregate game failures.")
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--candidate-agent", default=None)
    parser.add_argument(
        "--attribute-replays",
        action="store_true",
        help="Replay opponent crash observations through their agents.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    games: list[dict[str, Any]] = []
    for run in args.run:
        games.extend(load_games_from_run(run, candidate_agent=args.candidate_agent))
    report: dict[str, Any] = {"strata": aggregate_by_stratum(games)}

    if args.attribute_replays:
        attributions: Counter = Counter()
        for game in games:
            if classify_game(game)["category"] != CATEGORY_OPPONENT_ERROR_WIN:
                continue
            battle_dir = game.get("battle_dir")
            if not battle_dir:
                continue
            result = attribute_crash_from_replay(
                battle_dir,
                str(game["opponent_id"]),
                int(game["opponent_player_index"]),
            )
            label = ":".join(
                str(part)
                for part in (game["opponent_id"], result["origin"], result.get("frame"))
                if part
            )
            attributions[label] += 1
        report["crash_attribution"] = dict(sorted(attributions.items()))

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    print(text)


if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path

    _root = _Path(__file__).resolve().parents[2]
    for _p in (str(_root), str(_root / "src")):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)
    main()


__all__ = [
    "CATEGORY_CANDIDATE_AGENT_ERROR",
    "CATEGORY_CLEAN",
    "CATEGORY_INFRASTRUCTURE_INVALID",
    "CATEGORY_OPPONENT_ERROR_WIN",
    "ERROR_STATUSES",
    "MAX_INFRASTRUCTURE_INVALID_RATE",
    "aggregate_by_stratum",
    "attribute_crash_from_replay",
    "classify_game",
    "infrastructure_invalid_rates",
    "load_games_from_run",
    "stratum_key",
    "verified_opponent_error_win",
]
