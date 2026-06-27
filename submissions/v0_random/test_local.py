"""Run a local CABT self-play smoke test when kaggle_environments is installed."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

AREA_NAMES = {
    1: "deck",
    2: "hand",
    3: "discard",
    4: "active spot",
    5: "bench",
    6: "prizes",
    8: "temporary area",
}


def load_deck(path: Path) -> list[int]:
    return [int(line) for line in path.read_text().splitlines() if line.strip()]


def random_legal_action(obs_dict: dict) -> list[int]:
    select = obs_dict.get("select") or {}
    options = select.get("option") or []
    max_count = int(select.get("maxCount") or 0)

    if not options or max_count <= 0:
        return []

    count = min(max_count, len(options))
    return random.sample(range(len(options)), count)


def make_deck_agent(deck: list[int]):
    def deck_agent(obs_dict: dict) -> list[int]:
        if not obs_dict.get("select"):
            return deck
        return random_legal_action(obs_dict)

    return deck_agent


def load_card_names(project_root: Path) -> dict[int, str]:
    card_data_path = project_root / "data" / "EN_Card_Data.csv"
    names: dict[int, str] = {}
    if not card_data_path.exists():
        return names

    with card_data_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            card_id = row.get("Card ID")
            card_name = row.get("Card Name")
            if card_id and card_name:
                names.setdefault(int(card_id), card_name)
    return names


def card_name(card_id: int | None, names: dict[int, str]) -> str:
    if card_id is None:
        return "unknown card"
    return names.get(card_id, f"card #{card_id}")


def card_label(card: dict | None, names: dict[int, str]) -> str:
    if not card:
        return "none"
    name = card.get("name") or card_name(card.get("id"), names)
    hp = card.get("hp")
    max_hp = card.get("maxHp")
    energy_count = len(card.get("energies") or [])
    hp_text = f"{hp}/{max_hp} HP" if hp is not None and max_hp is not None else "HP unknown"
    return f"{name} ({hp_text}, {energy_count} energy)"


def pokemon_list(cards: list[dict] | None, names: dict[int, str]) -> str:
    cards = [card for card in cards or [] if card]
    if not cards:
        return "none"
    return ", ".join(card_label(card, names) for card in cards)


def summarize_player_state(player: dict, names: dict[int, str]) -> str:
    active = pokemon_list(player.get("active"), names)
    bench = pokemon_list(player.get("bench"), names)
    return (
        f"active: {active}; bench: {bench}; "
        f"hand: {player.get('handCount')}; deck: {player.get('deckCount')}; "
        f"prizes left: {len(player.get('prize') or [])}; "
        f"discard: {len(player.get('discard') or [])}"
    )


def format_draws(logs: list[dict], names: dict[int, str]) -> list[str]:
    by_player: dict[int, list[str]] = {0: [], 1: []}
    for log in logs:
        if log.get("type") == "Draw":
            by_player.setdefault(log.get("playerIndex", -1), []).append(
                card_name(log.get("cardId"), names)
            )
    lines = []
    for player_index in (0, 1):
        cards = by_player.get(player_index) or []
        if cards:
            lines.append(f"Player {player_index} drew: {', '.join(cards)}")
    return lines


def describe_log(log: dict, names: dict[int, str]) -> str | None:
    player = log.get("playerIndex")
    prefix = f"Player {player}" if player is not None else "Game"
    log_type = log.get("type")

    if log_type == "TurnStart":
        return f"{prefix}'s turn started."
    if log_type == "TurnEnd":
        return f"{prefix}'s turn ended."
    if log_type == "Draw":
        return f"{prefix} drew {card_name(log.get('cardId'), names)}."
    if log_type == "HasBasicPokemon":
        answer = "had" if log.get("hasBasicPokemon") else "did not have"
        return f"{prefix} {answer} a Basic Pokemon in the opening hand."
    if log_type == "MoveCard":
        name = card_name(log.get("cardId"), names)
        from_area = AREA_NAMES.get(log.get("fromArea"), f"area {log.get('fromArea')}")
        to_area = AREA_NAMES.get(log.get("toArea"), f"area {log.get('toArea')}")
        if log.get("fromArea") == 4 and log.get("toArea") == 3:
            return f"{prefix}'s active {name} went to the discard pile. This is probably a Knock Out."
        if log.get("fromArea") == 6 and log.get("toArea") == 2:
            return f"{prefix} took a prize card: {name}."
        if log.get("fromArea") == 8 and log.get("toArea") == 3:
            return f"{prefix} discarded {name} after resolving an attack or effect."
        return f"{prefix} moved {name} from {from_area} to {to_area}."
    if log_type == "Attach":
        energy = card_name(log.get("cardId"), names)
        target = card_name(log.get("cardIdTarget"), names)
        return f"{prefix} attached {energy} to {target}."
    if log_type == "Switch":
        active = card_name(log.get("cardIdActive"), names)
        bench = card_name(log.get("cardIdBench"), names)
        return f"{prefix} switched {active} with {bench}."
    if log_type == "Attack":
        attacker = card_name(log.get("cardId"), names)
        return f"{prefix} attacked with {attacker} using attack id {log.get('attackId')}."
    if log_type == "Damage":
        target = card_name(log.get("cardId"), names)
        value = log.get("value")
        if isinstance(value, int):
            amount = abs(value)
            return f"{prefix}'s {target} took {amount} damage."
        return f"{prefix}'s {target} damage changed by {value}."
    if log_type == "Result":
        result = log.get("result")
        reason = log.get("reason")
        if result in (0, 1):
            return f"Game ended: Player {result} won. Engine reason code: {reason}."
        if result == 2:
            return f"Game ended in a draw. Engine reason code: {reason}."
        return f"Game ended with result code {result}. Engine reason code: {reason}."
    return None


def important_log(log: dict) -> bool:
    return log.get("type") in {
        "TurnStart",
        "Draw",
        "MoveCard",
        "Attach",
        "Switch",
        "Attack",
        "Damage",
        "Result",
    }


def changed_counts(prev: dict | None, current: dict | None) -> list[str]:
    if not prev or not current:
        return []

    changes = []
    for player_index in (0, 1):
        before = (prev.get("players") or [])[player_index]
        after = (current.get("players") or [])[player_index]
        for key, label in (("deckCount", "deck"), ("handCount", "hand")):
            delta = after.get(key, 0) - before.get(key, 0)
            if delta:
                direction = "increased" if delta > 0 else "decreased"
                changes.append(
                    f"Player {player_index}'s {label} {direction} by {abs(delta)}."
                )

        prize_delta = len(after.get("prize") or []) - len(before.get("prize") or [])
        if prize_delta:
            if prize_delta < 0:
                changes.append(f"Player {player_index} took {abs(prize_delta)} prize card(s).")
            else:
                changes.append(f"Player {player_index}'s prize area gained {prize_delta} card(s).")

        discard_delta = len(after.get("discard") or []) - len(before.get("discard") or [])
        if discard_delta:
            changes.append(
                f"Player {player_index}'s discard pile changed by {discard_delta:+d} card(s)."
            )
    return changes


def first_visual_state(visualize: list[dict]) -> dict | None:
    for item in visualize:
        current = item.get("current")
        if current and current.get("players"):
            return current
    return None


def write_human_summary(env, output_dir: Path, names: dict[int, str]) -> None:
    summary_path = output_dir / "result_summary.txt"
    visualize = []
    if env.steps and env.steps[0] and env.steps[0][0].get("visualize"):
        visualize = env.steps[0][0]["visualize"]

    lines = [
        "CABT self-play smoke test finished.",
        "Local matchup: Player 0 uses deck_1.csv; Player 1 uses deck_2.csv.",
        f"Total environment steps: {len(env.steps)}",
        f"Readable battle frames: {len(visualize)}",
        "",
    ]

    if env.steps:
        final_step = env.steps[-1]
        lines.append("Final agent states:")
        for idx, state in enumerate(final_step):
            lines.append(
                f"- Player {idx}: status={state.get('status')}, "
                f"reward={state.get('reward')}, final action={state.get('action')}"
            )
        lines.append("")

    if not visualize:
        lines.append("No visualized battle trace was available.")
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    first_state = first_visual_state(visualize)
    if first_state:
        lines.append("Starting decks:")
        for player_index, player in enumerate(first_state.get("players") or []):
            deck_names = [
                card.get("name") or card_name(card.get("id"), names)
                for card in player.get("deck", [])
            ]
            counts = Counter(deck_names)
            compact = ", ".join(f"{name} x{count}" for name, count in counts.most_common())
            lines.append(f"- Player {player_index}: {compact}")
        lines.append("")

    lines.append("Opening setup:")
    for frame in visualize[:8]:
        for draw_line in format_draws(frame.get("logs") or [], names):
            lines.append(f"- {draw_line}")
        for log in frame.get("logs") or []:
            if log.get("type") in {"HasBasicPokemon", "MoveCard"}:
                text = describe_log(log, names)
                if text:
                    lines.append(f"- {text}")
    lines.append("")

    lines.append("Battle timeline:")
    prev_current = None
    timeline_count = 0
    max_timeline_lines = 260

    for frame_index, frame in enumerate(visualize):
        current = frame.get("current")
        logs = frame.get("logs") or []
        described = [describe_log(log, names) for log in logs if important_log(log)]
        described = [line for line in described if line]

        count_changes = changed_counts(prev_current, current)
        noteworthy = described or count_changes
        has_result = any((log.get("type") == "Result") for log in logs)
        has_attack = any((log.get("type") in {"Attack", "Damage"}) for log in logs)
        has_prize = any("prize" in line for line in count_changes)
        has_ko = any(
            log.get("type") == "MoveCard"
            and log.get("fromArea") == 4
            and log.get("toArea") == 3
            for log in logs
        )

        if noteworthy and (
            has_result or has_attack or has_prize or has_ko or frame_index < 12 or frame_index % 10 == 0
        ):
            turn = current.get("turn") if current else "?"
            actor = current.get("yourIndex") if current else "?"
            lines.append(f"Step {frame_index}, turn {turn}, next player to act: {actor}")
            for line in described[:8]:
                lines.append(f"- {line}")
                timeline_count += 1
            for line in count_changes[:6]:
                lines.append(f"- {line}")
                timeline_count += 1
            if has_attack or has_result or has_ko:
                for player_index, player in enumerate(current.get("players") or []):
                    lines.append(f"  Board P{player_index}: {summarize_player_state(player, names)}")
            lines.append("")

        if current:
            prev_current = current
        if timeline_count >= max_timeline_lines:
            lines.append("Timeline truncated after the first 260 readable events.")
            lines.append("")
            break

    final_frame = visualize[-1]
    final_current = final_frame.get("current") or {}
    lines.append("Final board:")
    for player_index, player in enumerate(final_current.get("players") or []):
        lines.append(f"- Player {player_index}: {summarize_player_state(player, names)}")

    result_logs = [log for log in final_frame.get("logs") or [] if log.get("type") == "Result"]
    if result_logs:
        lines.append("")
        lines.append("Result:")
        for log in result_logs:
            text = describe_log(log, names)
            if text:
                lines.append(f"- {text}")
        lines.append(
            "- Hint: if the losing player has deck=0 on the final board, this was probably a deck-out loss."
        )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_debug_outputs(env, output_dir: Path) -> None:
    steps_path = output_dir / "result_steps.json"

    steps_path.write_text(json.dumps(env.steps, indent=2, default=str), encoding="utf-8")
    project_root = output_dir.parents[1]
    names = load_card_names(project_root)
    write_human_summary(env, output_dir, names)


def main() -> None:
    try:
        from kaggle_environments import make
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "kaggle_environments is not installed here. "
            "Run this in a Kaggle notebook or install the competition environment locally."
        ) from exc

    deck_1 = load_deck(Path(__file__).with_name("deck_1.csv"))
    deck_2 = load_deck(Path(__file__).with_name("deck_2.csv"))
    print(f"Loaded deck 1 length: {len(deck_1)}")
    print(f"Loaded deck 2 length: {len(deck_2)}")
    try:
        env = make("cabt", configuration={"decks": [deck_1, deck_2]})
    except Exception as exc:
        raise SystemExit(
            "CABT could not be created. On macOS this usually means the native "
            "CABT engine library is Linux-only; run this test in Kaggle or in "
            "the Docker image from docker/cabt.Dockerfile."
        ) from exc

    env.run([make_deck_agent(deck_1), make_deck_agent(deck_2)])

    output_dir = Path(__file__).parent
    write_debug_outputs(env, output_dir)

    result_path = output_dir / "result.html"
    result_path.write_text(env.render(mode="html"), encoding="utf-8")
    print(f"Simulation finished. Render saved to {result_path}")
    print(f"Raw steps saved to {output_dir / 'result_steps.json'}")
    print(f"Summary saved to {output_dir / 'result_summary.txt'}")


if __name__ == "__main__":
    main()
