"""Load and write normalized game and decision trace records.

The loader is deliberately forgiving: Phase 1 must analyze historical
``outputs/evals`` runs even when policy JSONL traces or replay-derived fields
are absent.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from research import SCHEMA_VERSION
from pokemon_tcg_ai.actions import parse_action_options


@dataclass(frozen=True)
class GameRecord:
    schema_version: str
    run_id: str
    game_id: str
    candidate_player_index: int
    opponent_player_index: int
    candidate_agent: str | None
    opponent_agent: str | None
    p0_agent: str | None
    p1_agent: str | None
    deck_sources: dict[str, Any]
    seed: int | None
    steps: int | None
    duration_seconds: float | None
    rewards: list[Any]
    statuses: list[Any]
    winner: str | None
    winner_reason: str | None
    candidate_result: str
    opponent_result: str
    adjudicated_result: str
    adjudication_step: int | None
    adjudication_score: dict[str, Any] | None
    replay_path: str | None
    visualize_path: str | None
    viewer_path: str | None
    error: str | None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecisionTrace:
    schema_version: str
    run_id: str | None
    game_id: str
    policy_id: str | None
    player_index: int | None
    decision_index: int
    turn: int | None
    select_type: str | int | None
    context: str | int | None
    state_features: dict[str, float]
    action_features: list[dict[str, float]]
    ranked_actions: list[dict[str, Any]]
    chosen_index: int | None
    legal_count: int
    final_reward: float | None
    clean_result: str | None
    replay_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunData:
    run_id: str
    run_path: Path
    games: tuple[GameRecord, ...]
    decisions: tuple[DecisionTrace, ...]
    summary: dict[str, Any]

    @property
    def has_policy_traces(self) -> bool:
        return bool(self.decisions)


def load_run(
    run_path: Path,
    *,
    candidate_agent: str = "v1",
    policy_id: str | None = None,
) -> RunData:
    run_path = run_path.resolve()
    summary_path = run_path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing summary.json in {run_path}")

    summary = _read_json(summary_path)
    run_id = str(summary.get("run_id") or run_path.name)
    games: list[GameRecord] = []
    decisions: list[DecisionTrace] = []

    for ordinal, row in enumerate(summary.get("battles") or (), start=1):
        if not isinstance(row, dict):
            continue
        game = normalize_game_record(
            run_id,
            run_path,
            row,
            ordinal,
            candidate_agent=candidate_agent,
        )
        games.append(game)
        game_dir = _game_dir_for_row(run_path, row, ordinal)
        decisions.extend(
            load_policy_traces_for_game(
                game,
                game_dir,
                policy_id=policy_id,
            )
        )

    return RunData(
        run_id=run_id,
        run_path=run_path,
        games=tuple(games),
        decisions=tuple(decisions),
        summary=summary,
    )


def normalize_game_record(
    run_id: str,
    run_path: Path,
    row: dict[str, Any],
    ordinal: int,
    *,
    candidate_agent: str = "v1",
) -> GameRecord:
    agents = row.get("agents") or {}
    p0_agent = agents.get("p0")
    p1_agent = agents.get("p1")
    candidate_player_index = row.get("candidate_player_index")
    if candidate_player_index is None:
        candidate_player_index = _candidate_index_from_agents(
            p0_agent,
            p1_agent,
            candidate_agent,
        )
    candidate_player_index = int(candidate_player_index)
    opponent_player_index = int(row.get("opponent_player_index", 1 - candidate_player_index))
    result = classify_candidate_result(row, candidate_player_index)
    candidate_agent_name = p0_agent if candidate_player_index == 0 else p1_agent
    opponent_agent_name = p1_agent if candidate_player_index == 0 else p0_agent
    game_id = str(row.get("game_id") or f"battle_{int(row.get('battle') or ordinal):04d}")

    return GameRecord(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        game_id=game_id,
        candidate_player_index=candidate_player_index,
        opponent_player_index=opponent_player_index,
        candidate_agent=candidate_agent_name,
        opponent_agent=opponent_agent_name,
        p0_agent=p0_agent,
        p1_agent=p1_agent,
        deck_sources=dict(row.get("deck_sources") or {}),
        seed=_optional_int(row.get("seed")),
        steps=_optional_int(row.get("steps")),
        duration_seconds=_optional_float(row.get("duration_seconds")),
        rewards=list(row.get("rewards") or []),
        statuses=list(row.get("statuses") or []),
        winner=row.get("winner"),
        winner_reason=row.get("winner_reason"),
        candidate_result=result["candidate_result"],
        opponent_result=result["opponent_result"],
        adjudicated_result=result["adjudicated_result"],
        adjudication_step=_optional_int(row.get("adjudication_step")),
        adjudication_score=row.get("adjudication_score"),
        replay_path=_path_string(run_path, row.get("replay")),
        visualize_path=_path_string(run_path, row.get("visualize")),
        viewer_path=_path_string(run_path, row.get("viewer")),
        error=row.get("error"),
        raw=dict(row),
    )


def classify_candidate_result(row: dict[str, Any], candidate_player_index: int) -> dict[str, str]:
    statuses = list(row.get("statuses") or [])
    rewards = list(row.get("rewards") or [])
    winner = row.get("winner")
    reason = row.get("winner_reason")
    opponent_index = 1 - candidate_player_index
    candidate_status = _list_get(statuses, candidate_player_index)
    opponent_status = _list_get(statuses, opponent_index)

    if reason == "runner_error" or winner == "error" or row.get("error"):
        return _result("runner_error", "runner_error", "none")

    adjudicated_result = "none"
    if winner in {"p0_error_win", "p1_error_win"}:
        adjudicated_winner = 0 if str(winner).startswith("p0") else 1
        adjudicated_result = (
            "candidate_adjudicated_win"
            if adjudicated_winner == candidate_player_index
            else "candidate_adjudicated_loss"
        )

    if candidate_status == "ERROR" and opponent_status != "ERROR":
        return _result("our_error", "opponent_error", adjudicated_result)
    if opponent_status == "ERROR" and candidate_status != "ERROR":
        return _result("opponent_error", "our_error", adjudicated_result)
    if candidate_status == "ERROR" and opponent_status == "ERROR":
        return _result("unknown", "unknown", adjudicated_result)

    if winner == "draw":
        return _result("draw", "draw", adjudicated_result)
    if winner in {"p0", "p1"}:
        winner_index = 0 if winner == "p0" else 1
        if winner_index == candidate_player_index:
            return _result("clean_win", "clean_loss", adjudicated_result)
        return _result("clean_loss", "clean_win", adjudicated_result)

    candidate_reward = _list_get(rewards, candidate_player_index)
    opponent_reward = _list_get(rewards, opponent_index)
    if isinstance(candidate_reward, (int, float)) and isinstance(opponent_reward, (int, float)):
        if candidate_reward > opponent_reward:
            return _result("clean_win", "clean_loss", adjudicated_result)
        if candidate_reward < opponent_reward:
            return _result("clean_loss", "clean_win", adjudicated_result)
        return _result("draw", "draw", adjudicated_result)

    return _result("unknown", "unknown", adjudicated_result)


def load_policy_traces_for_game(
    game: GameRecord,
    game_dir: Path,
    *,
    policy_id: str | None = None,
) -> list[DecisionTrace]:
    traces: list[DecisionTrace] = []
    if not game_dir.exists():
        return traces

    paths = sorted(game_dir.glob("p*_policy.jsonl"))
    if not paths:
        paths = sorted(game_dir.glob("**/p*_policy.jsonl"))
    for path in paths:
        file_player_index = _player_index_from_trace_filename(path)
        decision_index = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                decision_index += 1
                traces.append(
                    normalize_decision_trace(
                        game,
                        row,
                        decision_index,
                        file_player_index=file_player_index,
                        policy_id=policy_id,
                    )
                )
    return traces


def normalize_decision_trace(
    game: GameRecord,
    row: dict[str, Any],
    decision_index: int,
    *,
    file_player_index: int | None = None,
    policy_id: str | None = None,
) -> DecisionTrace:
    select = row.get("select") or {}
    ranked_actions = _normalize_ranked_actions(select, list(row.get("ranked_actions") or []))
    chosen = row.get("chosen") or []
    chosen_index = chosen[0] if chosen else row.get("chosen_index")
    player_index = row.get("your_index", file_player_index)
    final_reward = _list_get(game.rewards, player_index) if isinstance(player_index, int) else None
    clean_result = (
        game.candidate_result
        if player_index == game.candidate_player_index
        else game.opponent_result
        if player_index == game.opponent_player_index
        else None
    )
    resolved_policy_id = policy_id
    if resolved_policy_id is None:
        resolved_policy_id = game.candidate_agent if player_index == game.candidate_player_index else game.opponent_agent

    return DecisionTrace(
        schema_version=SCHEMA_VERSION,
        run_id=game.run_id,
        game_id=game.game_id,
        policy_id=resolved_policy_id,
        player_index=_optional_int(player_index),
        decision_index=decision_index,
        turn=_optional_int(row.get("turn")),
        select_type=select.get("type", row.get("select_type")),
        context=select.get("context", row.get("context")),
        state_features=dict(row.get("state_features") or {}),
        action_features=list(row.get("action_features") or []),
        ranked_actions=ranked_actions,
        chosen_index=_optional_int(chosen_index),
        legal_count=len(ranked_actions),
        final_reward=_optional_float(final_reward),
        clean_result=clean_result,
        replay_path=game.replay_path,
    )


def _normalize_ranked_actions(select: dict[str, Any], ranked_actions: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for action in ranked_actions:
        if not isinstance(action, dict):
            continue
        updated = dict(action)
        raw = dict(updated.get("raw") or {})
        if "type" not in raw and updated.get("raw_type") is not None:
            raw["type"] = updated.get("raw_type")
        action_select = {
            "type": updated.get("select_type", select.get("type")),
            "context": updated.get("context", select.get("context")),
            "option": [raw],
        }
        parsed = parse_action_options({"select": action_select})
        if parsed:
            parsed_action = parsed[0]
            if parsed_action.kind.value != "unknown" or updated.get("kind") in {None, "unknown"}:
                updated["kind"] = parsed_action.kind.value
            updated.setdefault("select_type", parsed_action.select_type)
            updated.setdefault("context", parsed_action.context)
            updated.setdefault("raw_type", parsed_action.raw_type)
        normalized.append(updated)
    return normalized


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _result(candidate_result: str, opponent_result: str, adjudicated_result: str) -> dict[str, str]:
    return {
        "candidate_result": candidate_result,
        "opponent_result": opponent_result,
        "adjudicated_result": adjudicated_result,
    }


def _candidate_index_from_agents(p0_agent: Any, p1_agent: Any, candidate_agent: str) -> int:
    if p0_agent == candidate_agent:
        return 0
    if p1_agent == candidate_agent:
        return 1
    return 0


def _game_dir_for_row(run_path: Path, row: dict[str, Any], ordinal: int) -> Path:
    game_dir = row.get("game_dir")
    if game_dir:
        path = Path(game_dir)
        return path if path.is_absolute() else run_path / path
    battle = int(row.get("battle") or ordinal)
    return run_path / f"battle_{battle:04d}"


def _path_string(run_path: Path, value: Any) -> str | None:
    if value in {None, ""}:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    if path.exists():
        return str(path.resolve())
    candidate = run_path / path
    return str(candidate.resolve()) if candidate.exists() else str(path)


def _player_index_from_trace_filename(path: Path) -> int | None:
    name = path.name
    if name.startswith("p0_"):
        return 0
    if name.startswith("p1_"):
        return 1
    return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _list_get(values: list[Any], index: int | None) -> Any:
    if index is None or index < 0 or index >= len(values):
        return None
    return values[index]


__all__ = [
    "DecisionTrace",
    "GameRecord",
    "RunData",
    "classify_candidate_result",
    "load_run",
    "write_json",
    "write_jsonl",
]
