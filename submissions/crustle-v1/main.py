"""Kaggle CABT submission: Crustle wall/denial, no search.

Wraps the reviewed ``crustle`` policy (``CrustleWallPolicy``) from
``pokemon_tcg_ai.policies``. That port scored 0.834 [0.813, 0.853] and a
Bradley-Terry strength of 6.10 in the Stage-1 round robin, first of fourteen.

No search: ``CrustleWallPolicy`` is a rule-based ``ReviewedArchetypePolicy``
and never touches the bounded-search path, so the ``strategic_search`` runtime
gate is irrelevant here. Stage-1 measured it at 0.2 ms mean / 13.9 ms p95 per
decision.

Contract, from ``TrackedPolicyAgent``:
  * an observation with no ``select`` is the engine asking for the deck list;
  * otherwise return the chosen option indices for the actionable prompt.

This agent must never raise. A crash forfeits the game, so every failure path
falls back to a legal selection instead.
"""

from __future__ import annotations

import os
import sys
import traceback
from typing import Any

_KAGGLE = "/kaggle_simulations/agent"
_BASE = os.path.dirname(
    os.path.abspath(globals().get("__file__", os.path.join(_KAGGLE, "main.py")))
)


def _resolve(name: str) -> str:
    """Find a bundled file whether run locally or under Kaggle's agent dir."""

    for root in (_BASE, _KAGGLE, os.getcwd()):
        candidate = os.path.join(root, name)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(_BASE, name)


for _root in (_BASE, _KAGGLE):
    if os.path.isdir(_root) and _root not in sys.path:
        sys.path.insert(0, _root)


def _load_deck() -> list[int]:
    with open(_resolve("deck.csv"), "r", encoding="utf-8") as handle:
        rows = [line.strip() for line in handle if line.strip()]
    return [int(value) for value in rows[:60]]


DECK: list[int] = _load_deck()

_STATE: dict[str, Any] = {"ready": False, "policy": None, "error": None}


def _warm() -> None:
    """Load the card database at import, not on the first decision.

    Measured at ~1.3 s. Paying that inside the first ``agent()`` call risks a
    per-step timeout, which forfeits the game; agent load is the cheap place to
    spend it. Wrapped so an import-time failure still leaves a callable agent
    that plays legal moves instead of killing the process.
    """

    try:
        from pokemon_tcg_ai.card_db import load_card_db
        from pokemon_tcg_ai.links import build_definition_link_index

        cards = load_card_db(_resolve("EN_Card_Data.csv"))
        _STATE["cards"] = cards
        _STATE["links"] = build_definition_link_index(cards)
        _STATE["warm"] = True
    except Exception:
        _STATE["warm"] = False
        _STATE["error"] = traceback.format_exc()
        print(f"crustle warmup failed:\n{_STATE['error']}", file=sys.stderr)


def _init(seat: int) -> None:
    """Seat-dependent construction only; the expensive half is already done."""

    from pokemon_tcg_ai.policies.archetype_notebooks import CrustleWallPolicy

    if not _STATE.get("warm"):
        _warm()
    _STATE["policy"] = CrustleWallPolicy(
        deck=DECK,
        cards=_STATE["cards"],
        seed=0,
        seat=seat,
    )
    _STATE["ready"] = True


def _fallback(raw: Any) -> list[int]:
    """A legal selection derived from the raw prompt, with no dependencies.

    Deliberately does not import the package: this path exists precisely for
    the case where the package is what failed.
    """

    try:
        select = raw.get("select") or {}
        options = select.get("options") or []
        if not options:
            return []
        minimum = select.get("minCount")
        maximum = select.get("maxCount")
        minimum = 0 if minimum is None else int(minimum)
        maximum = len(options) if maximum is None else int(maximum)
        if maximum <= 0:
            return []
        count = min(max(minimum, 1), maximum, len(options))
        return list(range(count))
    except Exception:
        return [0]


def agent(observation: Any, configuration: Any = None) -> list[int]:
    try:
        raw = dict(observation)
    except Exception:
        return [0]

    # No prompt means the engine is asking which deck to play.
    if raw.get("select") is None:
        return list(DECK)

    try:
        if not _STATE["ready"]:
            seat = int(((raw.get("current") or {}).get("yourIndex")) or 0)
            _init(seat)

        from pokemon_tcg_ai.observation import parse_observation

        parsed = parse_observation(raw, definition_index=_STATE["links"])
        if parsed.actionable_prompt is None:
            return _fallback(raw)
        decision = _STATE["policy"].decide(parsed)
        chosen = list(decision.selected_indices)
        if not chosen and (parsed.actionable_prompt.min_count or 0) > 0:
            return _fallback(raw)
        return chosen
    except Exception:
        if _STATE.get("error") is None:
            _STATE["error"] = traceback.format_exc()
            print(f"crustle agent fell back:\n{_STATE['error']}", file=sys.stderr)
        return _fallback(raw)


_warm()
