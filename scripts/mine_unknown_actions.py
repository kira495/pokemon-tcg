from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pokemon_tcg_ai.actions import ActionKind, parse_action_options
from scripts.render_battle import write_viewer


def main() -> None:
    args = parse_args()
    out_dir = args.out or _default_out_dir(args.runs)
    out_dir.mkdir(parents=True, exist_ok=True)

    mined = mine_runs(args.runs)
    selected = select_debug_games(mined["unresolved_by_game"])
    render_debug_games(out_dir, selected)
    write_outputs(out_dir, mined, selected)
    print_summary(out_dir, mined, selected)

    if args.fail_on_unknown and mined["unresolved_total"]:
        raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine unresolved CABT action tuples from policy JSONL traces.")
    parser.add_argument("runs", nargs="+", type=Path, help="outputs/evals or outputs/research run directories.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fail-on-unknown", action="store_true")
    return parser.parse_args()


def mine_runs(runs: list[Path]) -> dict[str, Any]:
    unresolved_by_game: dict[tuple[str, str, str, str, str], Counter[tuple[Any, Any, Any]]] = defaultdict(Counter)
    unresolved_examples: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = defaultdict(list)
    unresolved_counts: Counter[tuple[Any, Any, Any]] = Counter()
    legacy_fixed_counts: Counter[tuple[tuple[Any, Any, Any], str]] = Counter()
    legacy_unknown_total = 0
    decisions = 0
    ranked_actions = 0

    for run in runs:
        for policy_path in sorted(run.glob("games/*/battle_*/p*_policy.jsonl")):
            game_id = policy_path.parts[-3]
            battle = policy_path.parts[-2]
            player = policy_path.name.removesuffix("_policy.jsonl")
            replay_path = policy_path.parent / "replay.json"
            for line_no, line in enumerate(policy_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                decisions += 1
                select = row.get("select") or {}
                for action in row.get("ranked_actions") or []:
                    if not isinstance(action, dict):
                        continue
                    ranked_actions += 1
                    parsed_kind, triple = _parse_kind(select, action)
                    if action.get("kind") == ActionKind.UNKNOWN.value:
                        legacy_unknown_total += 1
                    if parsed_kind == ActionKind.UNKNOWN.value:
                        key = (str(run), game_id, battle, player, str(replay_path))
                        unresolved_by_game[key][triple] += 1
                        unresolved_counts[triple] += 1
                        unresolved_examples[triple].append(
                            {
                                "run": str(run),
                                "game_id": game_id,
                                "battle": battle,
                                "player": player,
                                "turn": row.get("turn"),
                                "line": line_no,
                                "policy_path": str(policy_path),
                                "replay_path": str(replay_path),
                                "raw": action.get("raw") or {},
                            }
                        )
                    elif action.get("kind") == ActionKind.UNKNOWN.value:
                        legacy_fixed_counts[(triple, parsed_kind)] += 1

    return {
        "runs": [str(run) for run in runs],
        "decisions": decisions,
        "ranked_actions": ranked_actions,
        "legacy_unknown_total": legacy_unknown_total,
        "legacy_fixed_counts": legacy_fixed_counts,
        "unresolved_counts": unresolved_counts,
        "unresolved_examples": unresolved_examples,
        "unresolved_by_game": unresolved_by_game,
        "unresolved_total": sum(unresolved_counts.values()),
    }


def _parse_kind(select: dict[str, Any], action: dict[str, Any]) -> tuple[str, tuple[Any, Any, Any]]:
    raw = dict(action.get("raw") or {})
    if "type" not in raw and action.get("raw_type") is not None:
        raw["type"] = action.get("raw_type")
    action_select = {
        "type": action.get("select_type", select.get("type")),
        "context": action.get("context", select.get("context")),
        "option": [raw],
    }
    parsed = parse_action_options({"select": action_select})
    if not parsed:
        return ActionKind.UNKNOWN.value, (action_select["type"], action_select["context"], raw.get("type"))
    action_option = parsed[0]
    return action_option.kind.value, (action_option.select_type, action_option.context, action_option.raw_type)


def select_debug_games(
    by_game: dict[tuple[str, str, str, str, str], Counter[tuple[Any, Any, Any]]]
) -> list[dict[str, Any]]:
    remaining: set[tuple[Any, Any, Any]] = set()
    for counter in by_game.values():
        remaining.update(counter)

    selected: list[dict[str, Any]] = []
    while remaining:
        key, counter = max(
            by_game.items(),
            key=lambda item: (
                len(set(item[1]) & remaining),
                sum(item[1][triple] for triple in set(item[1]) & remaining),
            ),
        )
        covered = set(counter) & remaining
        run, game_id, battle, player, replay_path = key
        selected.append(
            {
                "run": run,
                "game_id": game_id,
                "battle": battle,
                "player": player,
                "replay_path": replay_path,
                "covered_triples": sorted(covered),
                "unknown_counts_in_game": {str(triple): counter[triple] for triple in sorted(counter)},
            }
        )
        remaining -= covered
    return selected


def render_debug_games(out_dir: Path, selected: list[dict[str, Any]]) -> None:
    for index, record in enumerate(selected, start=1):
        replay_path = Path(record["replay_path"])
        if not replay_path.exists():
            continue
        html_path = out_dir / f"{index:02d}_{record['game_id']}.html"
        write_viewer(replay_path, html_path, title=f"{index:02d} {record['game_id']}")
        record["html_path"] = str(html_path)


def write_outputs(out_dir: Path, mined: dict[str, Any], selected: list[dict[str, Any]]) -> None:
    serializable = {
        "schema_version": "research.unknown_actions.v1",
        "source_runs": mined["runs"],
        "decisions": mined["decisions"],
        "ranked_actions": mined["ranked_actions"],
        "legacy_unknown_total": mined["legacy_unknown_total"],
        "legacy_fixed_total": sum(mined["legacy_fixed_counts"].values()),
        "unresolved_total": mined["unresolved_total"],
        "unique_unresolved_triples": len(mined["unresolved_counts"]),
        "unresolved_counts": {str(triple): count for triple, count in mined["unresolved_counts"].most_common()},
        "legacy_fixed_counts": {
            f"{triple} -> {kind}": count
            for (triple, kind), count in mined["legacy_fixed_counts"].most_common()
        },
        "debug_battles": selected,
    }
    (out_dir / "index.json").write_text(json.dumps(serializable, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(readme_text(mined, selected), encoding="utf-8")


def readme_text(mined: dict[str, Any], selected: list[dict[str, Any]]) -> str:
    lines = [
        "# Unknown Action Mining Report",
        "",
        f"- source_runs: {', '.join(mined['runs'])}",
        f"- decisions: {mined['decisions']}",
        f"- ranked_actions: {mined['ranked_actions']}",
        f"- legacy_unknown_total: {mined['legacy_unknown_total']}",
        f"- legacy_fixed_total: {sum(mined['legacy_fixed_counts'].values())}",
        f"- unresolved_total: {mined['unresolved_total']}",
        f"- unique_unresolved_triples: {len(mined['unresolved_counts'])}",
        "",
    ]
    lines.extend(["## Unresolved Triples", ""])
    if mined["unresolved_counts"]:
        for triple, count in mined["unresolved_counts"].most_common():
            example = mined["unresolved_examples"][triple][0]
            lines.append(f"- {count}x `{triple}` example={example['game_id']} turn={example['turn']}")
    else:
        lines.append("- none")
    lines.extend(["", "## Rendered Debug Battles", ""])
    if selected:
        for index, record in enumerate(selected, start=1):
            html_path = Path(record.get("html_path", "")).name
            triples = ", ".join(f"`{tuple(triple)}`" for triple in record["covered_triples"])
            if html_path:
                lines.append(f"- {index:02d}. [{record['game_id']}]({html_path}) covers={triples}")
            else:
                lines.append(f"- {index:02d}. {record['game_id']} covers={triples}")
            lines.append(f"  - replay: `{record['replay_path']}`")
            lines.append(f"  - policy: `{record['run']}/games/{record['game_id']}/{record['battle']}/{record['player']}_policy.jsonl`")
    else:
        lines.append("- none")
    lines.extend(["", "## Legacy Unknowns Fixed By Current Parser", ""])
    if mined["legacy_fixed_counts"]:
        for (triple, kind), count in mined["legacy_fixed_counts"].most_common(50):
            lines.append(f"- {count}x `{triple}` -> `{kind}`")
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def print_summary(out_dir: Path, mined: dict[str, Any], selected: list[dict[str, Any]]) -> None:
    print(f"wrote unknown action report: {out_dir}")
    print(f"legacy_unknown_total: {mined['legacy_unknown_total']}")
    print(f"legacy_fixed_total: {sum(mined['legacy_fixed_counts'].values())}")
    print(f"unresolved_total: {mined['unresolved_total']}")
    print(f"unique_unresolved_triples: {len(mined['unresolved_counts'])}")
    print(f"rendered_debug_battles: {len(selected)}")


def _default_out_dir(runs: list[Path]) -> Path:
    if len(runs) == 1:
        name = runs[0].name
    else:
        name = "multi_run"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return ROOT / "outputs" / "research" / "unknown_actions" / f"{name}_{stamp}"


if __name__ == "__main__":
    main()
