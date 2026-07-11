from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping


def _agent_root() -> Path:
    root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    if (root / "deck.csv").exists():
        return root
    kaggle_root = Path("/kaggle_simulations/agent")
    if (kaggle_root / "deck.csv").exists():
        return kaggle_root
    return root


ROOT = _agent_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pokemon_tcg_ai.actions import parse_action_options
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.features_registry import load_vector_spec
from pokemon_tcg_ai.policy import LexicographicPriorityPredictor, score_actions
from pokemon_tcg_ai.state import parse_snapshot


@lru_cache(maxsize=1)
def _deck() -> tuple[int, ...]:
    deck_path = ROOT / "deck.csv"
    with deck_path.open("r", encoding="utf-8") as file:
        deck = tuple(int(line.strip()) for line in file if line.strip())
    if len(deck) != 60:
        raise RuntimeError(f"deck.csv contains {len(deck)} cards, expected 60")
    return deck


@lru_cache(maxsize=1)
def _policy_resources():
    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    vector_spec = load_vector_spec(
        ROOT / "configs" / "features" / "v1_state.txt",
        ROOT / "configs" / "features" / "v1_action.txt",
    )
    return cards, vector_spec, LexicographicPriorityPredictor()


def _fallback_choice(select: Mapping[str, Any]) -> list[int]:
    options = select.get("option") or ()
    max_count = int(select.get("maxCount") or 0)
    return list(range(min(max_count, len(options))))


# Fallback telemetry: silent degradation to CABT first-k order masks bugs and
# contaminates any data collected from live games, so every fallback is
# counted and logged to stderr (visible in Kaggle episode logs).
_FALLBACK_STATS = {"count": 0}


def _note_fallback(reason: str) -> None:
    _FALLBACK_STATS["count"] += 1
    print(
        f"pokemon_tcg_ai fallback #{_FALLBACK_STATS['count']}: {reason}",
        file=sys.stderr,
        flush=True,
    )


def agent(obs_dict: dict[str, Any], configuration: Any = None) -> list[int]:
    select = obs_dict.get("select")
    if select is None:
        return list(_deck())
    if not isinstance(select, Mapping):
        return []

    max_count = int(select.get("maxCount") or 0)
    if max_count <= 0:
        return []

    fallback = _fallback_choice(select)
    try:
        cards, vector_spec, predictor = _policy_resources()
        snapshot = parse_snapshot(obs_dict, cards)
        actions = parse_action_options(obs_dict)
        if snapshot is None or not actions:
            _note_fallback("unparseable_observation")
            return fallback

        ranked = score_actions(snapshot, actions, cards, vector_spec, predictor)
        chosen = [row.action.index for row in ranked[:max_count]]
        if len(chosen) < max_count:
            seen = set(chosen)
            chosen.extend(index for index in fallback if index not in seen)
        return chosen[:max_count]
    except Exception as exc:
        _note_fallback(f"{type(exc).__name__}: {exc}")
        return fallback
