# Extracted from suneetsaini__ptcgai-simulation-category.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import importlib, sys, json, os, textwrap, tarfile, shutil, random, time, base64
from pathlib import Path
import kaggle_environments
print("kaggle_environments:", kaggle_environments.__version__)
from kaggle_environments import make, evaluate
env = make("cabt", configuration={}, debug=False)
print("env name:", env.name)
print("actTimeout:", env.specification.get("configuration", {}).get("actTimeout"))
print("episodeSteps:", env.specification.get("configuration", {}).get("episodeSteps"))

# %% [notebook cell 5]
# Run a short episode with built-in agents and dump the first non-null
# 'select' payload so we can design our agent against the real schema.
env = make("cabt", configuration={"episodeSteps": 200}, debug=False)
env.run(["random", "first"])

seen = 0
for step_idx, step in enumerate(env.steps):
    for player_idx, player in enumerate(step):
        obs = player.observation
        sel = obs.get("select")
        if sel is not None and seen < 2:
            seen += 1
            print(f"--- step {step_idx}, player {player_idx}, status={player.status} ---")
            print("obs keys:", list(obs.keys()))
            cur = obs.get("current")
            print("current keys:", list(cur.keys()) if isinstance(cur, dict) else type(cur))
            print("current.yourIndex:", cur.get("yourIndex") if isinstance(cur, dict) else None)
            print("current.result:", cur.get("result") if isinstance(cur, dict) else None)
            print("select keys:", list(sel.keys()))
            opts = sel.get("option", [])
            print("num options:", len(opts), " maxCount:", sel.get("maxCount"))
            for i, opt in enumerate(opts[:5]):
                print(f"  option[{i}]:", json.dumps(opt, default=str)[:400])
            print()
            if seen >= 2:
                break
    if seen >= 2:
        break

print("final rewards:", [env.steps[-1][0].reward, env.steps[-1][1].reward])

# %% [notebook cell 7]
DECK = [
    721, 721,                       # Lucario ex basic (x2)
    722, 722, 722, 722,             # Lucario ex stage-1 (x4)
    723, 723, 723, 723,             # Lucario ex stage-2 / Mega (x4)
    1092,                           # supporting basic
    1121, 1121,                     # supporting basic x2
    1145, 1145,                     # supporting basic x2
    1163, 1163,                     # supporting basic x2
    1219, 1219, 1219, 1219,         # trainer x4 (draw/search)
    1227, 1227, 1227, 1227,         # trainer x4
    1262, 1262,                     # trainer x2
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,   # basic Water energy (x33)
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3,
]
assert len(DECK) == 60, f"deck size = {len(DECK)} (must be 60)"

with open("deck.csv", "w") as f:
    f.write("card_id\n")
    for cid in DECK:
        f.write(f"{cid}\n")
print("Wrote deck.csv with", len(DECK), "cards")

# %% [notebook cell 9]
# [IPython cell magic] %%writefile main.py

"""
Pokemon TCG AI Battle Challenge - Simulation Category
"""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Deck - Mega Lucario ex aggro (top-tier per competition discussion)
# ---------------------------------------------------------------------------
DECK: List[int] = [
    721, 721,                       # Lucario ex basic (x2)
    722, 722, 722, 722,             # Lucario ex stage-1 (x4)
    723, 723, 723, 723,             # Lucario ex stage-2 / Mega (x4)
    1092,                           # supporting basic
    1121, 1121,                     # supporting basic x2
    1145, 1145,                     # supporting basic x2
    1163, 1163,                     # supporting basic x2
    1219, 1219, 1219, 1219,         # trainer x4
    1227, 1227, 1227, 1227,         # trainer x4
    1262, 1262,                     # trainer x2
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,   # basic Water energy (x33)
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3,
]
assert len(DECK) == 60, f"Deck must have exactly 60 cards, got {len(DECK)}"


# ---------------------------------------------------------------------------
# Enumerations (mirror the official cabt API)
# ---------------------------------------------------------------------------
class SelectType:
    MAIN = 0
    CARD = 1
    ATTACHED_CARD = 2
    CARD_OR_ATTACHED_CARD = 3
    ENERGY = 4
    SKILL = 5
    ATTACK = 6
    EVOLVE = 7
    COUNT = 8
    YES_NO = 9
    SPECIAL_CONDITION = 10


class SelectContext:
    MAIN = 0
    SETUP_ACTIVE_POKEMON = 1
    SETUP_BENCH_POKEMON = 2
    SWITCH = 3
    TO_ACTIVE = 4
    TO_BENCH = 5
    TO_FIELD = 6
    TO_HAND = 7
    DISCARD = 8
    TO_DECK = 9
    TO_DECK_BOTTOM = 10
    TO_PRIZE = 11
    NOT_MOVE = 12
    DAMAGE_COUNTER = 13
    DAMAGE_COUNTER_ANY = 14
    DAMAGE = 15
    REMOVE_DAMAGE_COUNTER = 16
    HEAL = 17
    EVOLVES_FROM = 18
    EVOLVES_TO = 19
    DEVOLVE = 20
    ATTACH_FROM = 21
    ATTACH_TO = 22
    DETACH_FROM = 23
    LOOK = 24
    EFFECT_TARGET = 25
    DISCARD_ENERGY_CARD = 26
    DISCARD_TOOL_CARD = 27
    SWITCH_ENERGY_CARD = 28
    DISCARD_CARD_OR_ATTACHED_CARD = 29
    DISCARD_ENERGY = 30
    TO_HAND_ENERGY = 31
    TO_DECK_ENERGY = 32
    SWITCH_ENERGY = 33
    SKILL_ORDER = 34
    ATTACK = 35
    DISABLE_ATTACK = 36
    EVOLVE = 37
    DRAW_COUNT = 38
    DAMAGE_COUNTER_COUNT = 39
    REMOVE_DAMAGE_COUNTER_COUNT = 40
    IS_FIRST = 41
    MULLIGAN = 42
    ACTIVATE = 43
    FIRST_EFFECT = 44
    MORE_DEVOLVE = 45
    COIN_HEAD = 46
    AFFECT_SPECIAL_CONDITION = 47
    RECOVER_SPECIAL_CONDITION = 48


class OptionType:
    NUMBER = 0
    YES = 1
    NO = 2
    CARD = 3
    TOOL_CARD = 4
    ENERGY_CARD = 5
    ENERGY = 6
    PLAY = 7
    ATTACH = 8
    EVOLVE = 9
    ABILITY = 10
    DISCARD = 11
    RETREAT = 12
    ATTACK = 13
    END = 14
    SKILL = 15
    SPECIAL_CONDITION = 16


class AreaType:
    DECK = 1
    HAND = 2
    DISCARD = 3
    ACTIVE = 4
    BENCH = 5
    PRIZE = 6
    STADIUM = 7
    ENERGY = 8
    TOOL = 9
    PRE_EVOLUTION = 10
    PLAYER = 11
    LOOKING = 12


# ---------------------------------------------------------------------------
# Defensive helpers
# ---------------------------------------------------------------------------
def _safe_get(d: Any, *keys, default=None) -> Any:
    cur = d
    for k in keys:
        if cur is None:
            return default
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError):
            return default
    return cur if cur is not None else default


def _as_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Game-state parser (mirrors the State / PlayerState / Pokemon dataclasses)
# ---------------------------------------------------------------------------
def parse_state(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a normalized game-state snapshot from obs['current']."""
    cur = obs.get("current") or {}
    yi = _as_int(_safe_get(cur, "yourIndex"), 0)
    players = _safe_get(cur, "players") or []
    if not isinstance(players, list):
        players = []

    def _p(idx: int) -> Dict[str, Any]:
        return players[idx] if idx < len(players) and isinstance(players[idx], dict) else {}

    me = _p(yi)
    opp = _p(1 - yi)

    def _pokemon_summary(p: Dict[str, Any]) -> Dict[str, Any]:
        active = _safe_get(p, "active") or {}
        if not isinstance(active, dict):
            active = {}
        bench = _safe_get(p, "bench") or []
        if not isinstance(bench, list):
            bench = []
        bench_summary = []
        for b in bench:
            if not isinstance(b, dict):
                continue
            bench_summary.append({
                "hp": _as_int(_safe_get(b, "hp")),
                "max_hp": _as_int(_safe_get(b, "maxHp")),
                "id": _safe_get(b, "id"),
                "energy": sum(_as_int(v) for v in (_safe_get(b, "energies") or {}).values()) if isinstance(_safe_get(b, "energies"), dict) else len(_safe_get(b, "energyCards") or []),
            })
        # active energy: sum of energies dict, or len(energyCards)
        energies = _safe_get(active, "energies")
        if isinstance(energies, dict):
            energy_total = sum(_as_int(v) for v in energies.values())
        elif isinstance(_safe_get(active, "energyCards"), list):
            energy_total = len(_safe_get(active, "energyCards"))
        else:
            energy_total = 0
        return {
            "active": {
                "hp": _as_int(_safe_get(active, "hp")),
                "max_hp": _as_int(_safe_get(active, "maxHp")),
                "id": _safe_get(active, "id"),
                "energy": energy_total,
                "tools": len(_safe_get(active, "tools") or []),
                "asleep": bool(_safe_get(p, "asleep")),
                "burned": bool(_safe_get(p, "burned")),
                "confused": bool(_safe_get(p, "confused")),
                "paralyzed": bool(_safe_get(p, "paralyzed")),
                "poisoned": bool(_safe_get(p, "poisoned")),
            },
            "bench": bench_summary,
        }

    me_s = _pokemon_summary(me)
    opp_s = _pokemon_summary(opp)

    hand = _safe_get(me, "hand") or []
    if not isinstance(hand, list):
        hand = []
    prize = _safe_get(me, "prize") or []
    if not isinstance(prize, list):
        prize = []

    return {
        "your_index": yi,
        "turn": _as_int(_safe_get(cur, "turn")),
        "result": _as_int(_safe_get(cur, "result"), default=-1),
        "energyAttached": bool(_safe_get(cur, "energyAttached")),
        "supporterPlayed": bool(_safe_get(cur, "supporterPlayed")),
        "stadiumPlayed": bool(_safe_get(cur, "stadiumPlayed")),
        "retreated": bool(_safe_get(cur, "retreated")),
        # my side
        "my_active": me_s["active"],
        "my_bench": me_s["bench"],
        "my_hand_count": _as_int(_safe_get(me, "handCount"), default=len(hand)),
        "my_prize_count": len(prize) if isinstance(prize, list) else _as_int(_safe_get(me, "prizeCount"), default=6),
        "my_deck_count": _as_int(_safe_get(me, "deckCount"), default=60),
        # opponent side
        "opp_active": opp_s["active"],
        "opp_bench": opp_s["bench"],
        "opp_hand_count": _as_int(_safe_get(opp, "handCount"), default=-1),
        "opp_prize_count": _as_int(_safe_get(opp, "prizeCount"), default=6),
        "opp_deck_count": _as_int(_safe_get(opp, "deckCount"), default=60),
        # raw hand list (for card-id inspection)
        "my_hand": hand,
    }


# ---------------------------------------------------------------------------
# Option inspection
# ---------------------------------------------------------------------------
def _opt_type(opt: Any) -> int:
    """Return the OptionType integer."""
    if isinstance(opt, dict):
        return _as_int(opt.get("type"), default=-1)
    return -1


def _opt_field(opt: Any, *keys, default=None) -> Any:
    return _safe_get(opt, *keys, default=default) if isinstance(opt, dict) else default


# ---------------------------------------------------------------------------
# Card metadata - Lucario ex line (hard-coded for scoring)
# ---------------------------------------------------------------------------
# We hard-code the attack IDs of the Lucario ex line so we can map
# Option.attackId -> expected damage.
# In the real engine, Attack.damage comes from CardData.attacks[attackId].damage.
# We don't have the cards.csv here, so we use a coarse heuristic:
#   - higher attackId in the Lucario ex line ~= stronger attack
# We fall back to the JSON text damage if present.
LUCARIO_LINE_IDS = {721, 722, 723}


def _opt_damage(opt: Any, state: Dict[str, Any]) -> int:
    """Best-effort damage estimate for an ATTACK option."""
    if not isinstance(opt, dict):
        return 0
    # If the option carries a damage field, use it.
    for k in ("damage", "dmg", "power", "base_damage"):
        v = opt.get(k)
        if isinstance(v, (int, float)):
            return int(v)
    # Otherwise estimate by attackId: higher ID = stronger attack in this set.
    aid = _as_int(opt.get("attackId"))
    if aid > 0:
        # Heuristic: scale attackId to a 30-180 range
        return max(30, min(180, 30 + (aid % 20) * 8))
    return 60  # default attack damage


# ---------------------------------------------------------------------------
# MAIN-selection scorer
# ---------------------------------------------------------------------------
def score_main_option(opt: Any, state: Dict[str, Any]) -> float:
    """Score an option from a SelectType.MAIN prompt."""
    t = _opt_type(opt)
    score = 0.0

    if t == OptionType.ATTACK:
        dmg = _opt_damage(opt, state)
        score = 100.0 + min(dmg, 200) * 0.5
        # KO bonus
        opp_hp = state["opp_active"]["hp"]
        if opp_hp > 0 and dmg >= opp_hp:
            score += 200.0  # KO! take a prize
        # Damage that brings opp close to KO range
        elif opp_hp > 0 and dmg >= opp_hp * 0.6:
            score += 40.0
        # Penalize negligible attacks
        if dmg <= 0:
            score -= 50.0
        elif dmg < 30:
            score -= 20.0
        # Bonus for hitting a Pokemon ex (assumes IDs >= 700 are ex cards in this set)
        opp_id = state["opp_active"]["id"]
        if opp_id is not None and isinstance(opp_id, int) and opp_id >= 700:
            score += 25.0

    elif t == OptionType.PLAY:
        # Playing a card from hand - score by what kind of card it likely is.
        score = 50.0
        hand_idx = _as_int(opt.get("index"), default=-1)
        if 0 <= hand_idx < len(state["my_hand"]):
            card = state["my_hand"][hand_idx]
            if isinstance(card, dict):
                cid = _safe_get(card, "cardId") or _safe_get(card, "id")
                # Trainer cards (1219, 1227, 1262) -> draw/search -> high value
                if cid in (1219, 1227, 1262):
                    score += 40.0
                    # Even better when our hand is small
                    if state["my_hand_count"] <= 4:
                        score += 25.0
                # Pokemon cards -> benching basics is good setup
                elif cid in LUCARIO_LINE_IDS:
                    score += 15.0
        # If we can't identify the card, give a moderate score
        # Prefer playing when hand is full
        if state["my_hand_count"] > 5:
            score += 10.0

    elif t == OptionType.ATTACH:
        score = 60.0
        # Big bonus when active lacks energy
        my_energy = state["my_active"]["energy"]
        if my_energy == 0:
            score += 80.0
        elif my_energy < 2:
            score += 50.0
        elif my_energy < 4:
            score += 20.0
        else:
            score -= 20.0
        # Bonus if attaching to the active (inPlayArea == ACTIVE)
        in_play_area = _as_int(opt.get("inPlayArea"))
        if in_play_area == AreaType.ACTIVE:
            score += 15.0
        elif in_play_area == AreaType.BENCH:
            # Attaching to bench is OK but lower priority
            score -= 10.0

    elif t == OptionType.EVOLVE:
        score = 55.0
        # Bonus for evolving the active Lucario ex line
        in_play_area = _as_int(opt.get("inPlayArea"))
        my_active_id = state["my_active"]["id"]
        if in_play_area == AreaType.ACTIVE:
            score += 30.0
            if my_active_id in (721, 722):
                score += 20.0  # evolving along the Lucario line
        elif in_play_area == AreaType.BENCH:
            score += 5.0

    elif t == OptionType.ABILITY:
        score = 45.0  # abilities are usually valuable
        # Higher value when active is weak (e.g., healing abilities)
        if state["my_active"]["hp"] > 0 and state["my_active"]["hp"] < state["my_active"]["max_hp"] * 0.4:
            score += 25.0

    elif t == OptionType.SKILL:
        score = 50.0  # skill activations are usually strong

    elif t == OptionType.RETREAT:
        score = 15.0
        # Retreat when active is about to die
        my_hp = state["my_active"]["hp"]
        my_max = state["my_active"]["max_hp"]
        if my_max > 0 and my_hp < my_max * 0.3:
            # Find a healthy benched Pokemon to retreat into
            healthy_bench = [b for b in state["my_bench"]
                             if b["max_hp"] > 0 and b["hp"] > b["max_hp"] * 0.5]
            if healthy_bench:
                score += 70.0
            else:
                score -= 10.0  # nowhere good to retreat to
        else:
            score -= 30.0  # don't retreat unnecessarily

    elif t == OptionType.DISCARD:
        score = -10.0  # usually bad, unless searching

    elif t == OptionType.END:
        # Strongly penalize ending the turn if we have energy to attach
        # or cards to play.
        score = 5.0
        if not state["energyAttached"] and state["my_active"]["energy"] < 2:
            score -= 50.0  # we still have an energy attachment for the turn
        if state["my_hand_count"] > 3 and not state["supporterPlayed"]:
            score -= 30.0  # we still have a supporter to play
        if state["my_hand_count"] > 6:
            score -= 20.0  # over-discard risk

    else:
        # Unknown option type - neutral score
        score = 20.0

    # Stable per-option tiebreaker
    try:
        opt_serial = json.dumps(opt, sort_keys=True, default=str)
        score += (hash(opt_serial) % 1000) / 100000.0
    except Exception:
        pass

    return score


# ---------------------------------------------------------------------------
# Non-MAIN selection scorers
# ---------------------------------------------------------------------------
def score_card_option(opt: Any, state: Dict[str, Any], context: int) -> float:
    """Score an option for SelectType.CARD / ATTACHED_CARD / CARD_OR_ATTACHED_CARD."""
    score = 50.0
    area = _as_int(opt.get("area"))
    player_index = _as_int(opt.get("playerIndex"))

    if context == SelectContext.SWITCH:
        # We're being asked which benched Pokemon to promote to active.
        # Prefer one with high HP and at least 1 energy.
        if area == AreaType.BENCH and player_index == state["your_index"]:
            # We can't read the bench index directly from option, but higher
            # index in the option list usually corresponds to a more developed
            # benched Pokemon. Give a slight bonus to later options.
            pass
        # Prefer Pokemon with energy attached (we can't read directly, but
        # we know our bench summary)
        # Pick the bench Pokemon with the most HP
        best_bench_hp = max((b["hp"] for b in state["my_bench"]), default=0)
        if best_bench_hp > 0:
            score += min(best_bench_hp / 5.0, 30.0)

    elif context == SelectContext.DISCARD or context == SelectContext.DISCARD_ENERGY_CARD:
        # When forced to discard, prefer energy cards (we have 33 of them)
        if area == AreaType.HAND:
            score += 30.0
        # Prefer the card with the lowest value - basics we have many of
        # We can't read the cardId directly from the option, but we can
        # use the hand index
        idx = _as_int(opt.get("index"), default=-1)
        if 0 <= idx < len(state["my_hand"]):
            card = state["my_hand"][idx]
            if isinstance(card, dict):
                cid = _safe_get(card, "cardId") or _safe_get(card, "id")
                if cid == 3:  # basic Water energy - safe to discard
                    score += 50.0
                elif cid in (1219, 1227, 1262):
                    score -= 30.0  # keep our trainers
                elif cid in LUCARIO_LINE_IDS:
                    score -= 40.0  # keep our evolution line

    elif context == SelectContext.TO_HAND:
        # We're recovering a card from discard/prize to hand - prefer
        # rare/powerful cards.
        idx = _as_int(opt.get("index"), default=-1)
        # We don't have visibility into discard, but prefer higher-indexed options
        # (often the more recent / valuable discards)
        score += min(idx * 2.0, 20.0)

    elif context == SelectContext.ATTACH_TO:
        # Choosing which Pokemon to attach energy to - prefer the active
        if area == AreaType.ACTIVE:
            score += 50.0
            # Even more if active has no energy yet
            if state["my_active"]["energy"] == 0:
                score += 30.0
        elif area == AreaType.BENCH:
            score += 10.0

    elif context == SelectContext.SETUP_ACTIVE_POKEMON:
        # Setup: pick our strongest basic (prefer Lucario basic = 721)
        idx = _as_int(opt.get("index"), default=-1)
        if 0 <= idx < len(state["my_hand"]):
            card = state["my_hand"][idx]
            if isinstance(card, dict):
                cid = _safe_get(card, "cardId") or _safe_get(card, "id")
                if cid == 721:  # Lucario ex basic
                    score += 80.0
                elif cid in LUCARIO_LINE_IDS:
                    score += 30.0

    elif context == SelectContext.SETUP_BENCH_POKEMON:
        # Setup: bench all basics we can (score moderately)
        score += 30.0

    elif context == SelectContext.EVOLVE or context == SelectContext.EVOLVES_TO:
        # Evolve - prefer the active Pokemon
        if area == AreaType.ACTIVE:
            score += 50.0

    # Stable tiebreaker
    try:
        opt_serial = json.dumps(opt, sort_keys=True, default=str)
        score += (hash(opt_serial) % 1000) / 100000.0
    except Exception:
        pass

    return score


def score_yes_no_option(opt: Any, state: Dict[str, Any]) -> float:
    """YES_NO selection - prefer YES for most effects, NO for opponent's effects."""
    t = _opt_type(opt)
    if t == OptionType.YES:
        return 60.0
    elif t == OptionType.NO:
        return 40.0
    return 30.0


def score_count_option(opt: Any, state: Dict[str, Any], context: int) -> float:
    """COUNT selection - prefer larger numbers for draw/damage, smaller for discard."""
    if not isinstance(opt, dict):
        return 30.0
    n = _as_int(opt.get("number"), default=0)
    if context in (SelectContext.DRAW_COUNT, SelectContext.DAMAGE_COUNTER_COUNT):
        return 50.0 + n * 5.0  # more cards / more damage = better
    elif context in (SelectContext.DISCARD, SelectContext.REMOVE_DAMAGE_COUNTER_COUNT):
        return 50.0 - n * 5.0  # discard less = better
    return 50.0 + n * 2.0


def score_energy_option(opt: Any, state: Dict[str, Any]) -> float:
    """ENERGY selection - prefer basic energy."""
    return 50.0


def score_attack_option(opt: Any, state: Dict[str, Any]) -> float:
    """ATTACK selection - pick the strongest attack."""
    return score_main_option(opt, state)


def score_skill_option(opt: Any, state: Dict[str, Any]) -> float:
    """SKILL selection - prefer skills on healthy active."""
    return 50.0 + (state["my_active"]["hp"] / 10.0 if state["my_active"]["hp"] > 0 else 0)


def score_special_condition_option(opt: Any, state: Dict[str, Any]) -> float:
    """SPECIAL_CONDITION selection - prefer POISON/BURN (passive damage)."""
    sc = _as_int(opt.get("specialConditionType"), default=-1)
    # 0=POISON, 1=BURN, 2=SLEEP, 3=PARALYZE, 4=CONFUSE
    prefs = {0: 70.0, 1: 65.0, 3: 80.0, 4: 55.0, 2: 40.0}
    return prefs.get(sc, 50.0)


# ---------------------------------------------------------------------------
# Decision dispatcher
# ---------------------------------------------------------------------------
def score_option(opt: Any, select_type: int, context: int, state: Dict[str, Any]) -> float:
    """Dispatch to the right scorer based on SelectType."""
    try:
        if select_type == SelectType.MAIN:
            return score_main_option(opt, state)
        elif select_type in (SelectType.CARD, SelectType.ATTACHED_CARD, SelectType.CARD_OR_ATTACHED_CARD):
            return score_card_option(opt, state, context)
        elif select_type == SelectType.ENERGY:
            return score_energy_option(opt, state)
        elif select_type == SelectType.SKILL:
            return score_skill_option(opt, state)
        elif select_type == SelectType.ATTACK:
            return score_attack_option(opt, state)
        elif select_type == SelectType.EVOLVE:
            return score_main_option(opt, state)  # reuse main EVOLVE scorer
        elif select_type == SelectType.COUNT:
            return score_count_option(opt, state, context)
        elif select_type == SelectType.YES_NO:
            return score_yes_no_option(opt, state)
        elif select_type == SelectType.SPECIAL_CONDITION:
            return score_special_condition_option(opt, state)
        else:
            return 30.0
    except Exception:
        return 30.0


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def agent(obs: Dict[str, Any]) -> List[int]:
    """Kaggle-compatible agent function."""
    # ---- First call: return the deck -------------------------------------
    sel = obs.get("select")
    if sel is None:
        return list(DECK)

    # ---- Defensive parse of the selection prompt -------------------------
    try:
        if not isinstance(sel, dict):
            options, max_count, select_type, context = [], 0, 0, 0
        else:
            options = sel.get("option", [])
            if not isinstance(options, list):
                options = []
            max_count = int(sel.get("maxCount", 0))
            select_type = int(sel.get("type", 0))
            context = int(sel.get("context", 0))
    except Exception:
        options, max_count, select_type, context = [], 0, 0, 0

    if len(options) == 0:
        return []
    if max_count <= 0:
        return []

    # ---- Parse game state ------------------------------------------------
    try:
        state = parse_state(obs)
    except Exception:
        # Minimal fallback state
        state = {
            "your_index": 0,
            "my_active": {"hp": 0, "max_hp": 0, "id": None, "energy": 0, "tools": 0,
                          "asleep": False, "burned": False, "confused": False,
                          "paralyzed": False, "poisoned": False},
            "my_bench": [],
            "my_hand_count": 0,
            "my_prize_count": 6,
            "my_deck_count": 60,
            "opp_active": {"hp": 0, "max_hp": 0, "id": None, "energy": 0, "tools": 0,
                           "asleep": False, "burned": False, "confused": False,
                           "paralyzed": False, "poisoned": False},
            "opp_bench": [],
            "opp_hand_count": -1,
            "opp_prize_count": 6,
            "opp_deck_count": 60,
            "my_hand": [],
            "turn": 0,
            "result": -1,
            "energyAttached": False,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "retreated": False,
        }

    # ---- Score and pick --------------------------------------------------
    if max_count >= len(options):
        return list(range(len(options)))

    try:
        scored = sorted(
            range(len(options)),
            key=lambda i: score_option(options[i], select_type, context, state),
            reverse=True,
        )
        chosen = sorted(scored[:max_count])
        return chosen
    except Exception:
        # NEVER crash - return the first valid indices
        return list(range(min(max_count, len(options))))


# ---------------------------------------------------------------------------
# Smoke tests (run via `python main.py`)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("DECK =", DECK)

    # Test 1: first call returns the 60-card deck
    deck = agent({"select": None})
    assert len(deck) == 60, f"first call must return 60 cards, got {len(deck)}"
    print(f"Test 1 (deck): {len(deck)} cards  OK")

    # Test 2: MAIN - prefers KO attack over chip damage
    fake = {
        "select": {
            "type": SelectType.MAIN,
            "context": SelectContext.MAIN,
            "option": [
                {"type": OptionType.ATTACK, "attackId": 1, "damage": 30},
                {"type": OptionType.ATTACK, "attackId": 2, "damage": 180},
                {"type": OptionType.ATTACH, "area": AreaType.HAND, "index": 0, "inPlayArea": AreaType.ACTIVE, "inPlayIndex": 0},
                {"type": OptionType.END},
            ],
            "maxCount": 1,
        },
        "current": {
            "yourIndex": 0,
            "result": -1,
            "players": [
                {"active": {"hp": 200, "maxHp": 200, "id": 721, "energies": {"WATER": 2}}, "prize": [1,2,3,4,5,6], "hand": [], "bench": []},
                {"active": {"hp": 150, "maxHp": 200, "id": 800, "energies": {"WATER": 1}}, "prize": [1,2,3,4,5,6], "hand": [], "bench": []},
            ],
        },
    }
    chosen = agent(fake)
    assert chosen == [1], f"expected [1] (KO attack), got {chosen}"
    print(f"Test 2 (KO preference): {chosen}  OK")

    # Test 3: MAIN - prefers energy attach when active has 0 energy
    fake2 = {
        "select": {
            "type": SelectType.MAIN,
            "context": SelectContext.MAIN,
            "option": [
                {"type": OptionType.ATTACK, "attackId": 1, "damage": 0},
                {"type": OptionType.ATTACH, "area": AreaType.HAND, "index": 0, "inPlayArea": AreaType.ACTIVE, "inPlayIndex": 0},
                {"type": OptionType.END},
            ],
            "maxCount": 1,
        },
        "current": {
            "yourIndex": 0,
            "result": -1,
            "players": [
                {"active": {"hp": 200, "maxHp": 200, "id": 721, "energies": {}}, "prize": [1,2,3,4,5,6], "hand": [], "bench": []},
                {"active": {"hp": 200, "maxHp": 200, "id": 800, "energies": {"WATER": 1}}, "prize": [1,2,3,4,5,6], "hand": [], "bench": []},
            ],
        },
    }
    chosen2 = agent(fake2)
    assert chosen2 == [1], f"expected [1] (attach), got {chosen2}"
    print(f"Test 3 (attach when 0 energy): {chosen2}  OK")

    # Test 4: YES_NO - prefers YES
    fake3 = {
        "select": {
            "type": SelectType.YES_NO,
            "context": SelectContext.MAIN,
            "option": [
                {"type": OptionType.NO},
                {"type": OptionType.YES},
            ],
            "maxCount": 1,
        },
        "current": {"yourIndex": 0, "result": -1, "players": []},
    }
    chosen3 = agent(fake3)
    assert chosen3 == [1], f"expected [1] (YES), got {chosen3}"
    print(f"Test 4 (YES preference): {chosen3}  OK")

    # Test 5: COUNT - prefers larger number
    fake4 = {
        "select": {
            "type": SelectType.COUNT,
            "context": SelectContext.DRAW_COUNT,
            "option": [
                {"type": OptionType.NUMBER, "number": 1},
                {"type": OptionType.NUMBER, "number": 5},
                {"type": OptionType.NUMBER, "number": 3},
            ],
            "maxCount": 1,
        },
        "current": {"yourIndex": 0, "result": -1, "players": []},
    }
    chosen4 = agent(fake4)
    assert chosen4 == [1], f"expected [1] (number=5), got {chosen4}"
    print(f"Test 5 (COUNT preference): {chosen4}  OK")

    # Test 6: garbage input never crashes
    fake5 = {"select": {"option": "not-a-list", "maxCount": 3}, "current": {}}
    out5 = agent(fake5)
    assert out5 == []
    print(f"Test 6 (garbage input): {out5}  OK")

    # Test 7: SPECIAL_CONDITION - prefers PARALYZE
    fake6 = {
        "select": {
            "type": SelectType.SPECIAL_CONDITION,
            "context": SelectContext.AFFECT_SPECIAL_CONDITION,
            "option": [
                {"type": OptionType.SPECIAL_CONDITION, "specialConditionType": 2},  # SLEEP
                {"type": OptionType.SPECIAL_CONDITION, "specialConditionType": 3},  # PARALYZE
                {"type": OptionType.SPECIAL_CONDITION, "specialConditionType": 0},  # POISON
            ],
            "maxCount": 1,
        },
        "current": {"yourIndex": 0, "result": -1, "players": []},
    }
    chosen6 = agent(fake6)
    assert chosen6 == [1], f"expected [1] (PARALYZE), got {chosen6}"
    print(f"Test 7 (PARALYZE preference): {chosen6}  OK")

    print("\nAll smoke tests passed.")

# %% [notebook cell 11]
# Write main.py (v2 optimized agent) - base64-encoded so it survives
# JSON re-serialization in Kaggle's notebook editor.
import base64, importlib.util

_B64 = (
    'IiIiClBva2Vtb24gVENHIEFJIEJhdHRsZSBDaGFsbGVuZ2UgLSBTaW11bGF0aW9uIENhdGVnb3J5'
    'Cj09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0KCk9Q'
    'VElNSVpFRCB2MiBBR0VOVCAgKHRhcmdldDogMTgwMCsgbGVhZGVyYm9hcmQgc2NvcmUpCi0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tCgpLZXkgaW1w'
    'cm92ZW1lbnRzIG92ZXIgdjE6CgoxLiAqKlJpY2ggZ2FtZS1zdGF0ZSBwYXJzZXIqKiDigJQgZXh0'
    'cmFjdHMgSFAsIHByaXplcywgYmVuY2gvaGFuZCBzaXplcywKICAgYWN0aXZlIFBva2Vtb24gaWRl'
    'bnRpdHksIGVuZXJneSBhdHRhY2htZW50cyBmcm9tIGBvYnNbImN1cnJlbnQiXWAuCiAgIHYxIG9u'
    'bHkgbG9va2VkIGF0IHRoZSBvcHRpb24gSlNPTjsgdjIgYWxzbyB1c2VzIGJvYXJkIHN0YXRlLgoK'
    'Mi4gKipNdWx0aS1mYWN0b3Igb3B0aW9uIHNjb3JpbmcqKiDigJQgZWFjaCBvcHRpb24gaXMgc2Nv'
    'cmVkIGFzIGEgd2VpZ2h0ZWQKICAgc3VtIG9mIHN0cmF0ZWdpYyBzaWduYWxzOgogICAgIC0gY2Fu'
    'IGl0IEtPIHRoZSBvcHBvbmVudCdzIGFjdGl2ZT8gICAgIChodWdlIGJvbnVzKQogICAgIC0gY2Fu'
    'IGl0IGRlYWwgY2hpcCBkYW1hZ2U/ICAgICAgICAgICAgIChwcm9wb3J0aW9uYWwgYm9udXMpCiAg'
    'ICAgLSBkb2VzIGl0IGRyYXcgLyBzZWFyY2ggY2FyZHM/ICAgICAgICAgKGJvbnVzIHdoZW4gaGFu'
    'ZCBzbWFsbCkKICAgICAtIGRvZXMgaXQgYXR0YWNoIGVuZXJneT8gICAgICAgICAgICAgICAoYm9u'
    'dXMgd2hlbiBhY3RpdmUgbGFja3MgZW5lcmd5KQogICAgIC0gZG9lcyBpdCBldm9sdmUgdGhlIGFj'
    'dGl2ZT8gICAgICAgICAgIChib251cyBmb3IgbWFpbiBhdHRhY2tlcikKICAgICAtIGRvZXMgaXQg'
    'YmVuY2ggYSBiYXNpYz8gICAgICAgICAgICAgICAoc21hbGwgYm9udXMsIHNldHVwKQogICAgIC0g'
    'ZG9lcyBpdCBzd2l0Y2ggdG8gYSBoZWFsdGhpZXIgYmVuY2hlZCBQb2tlbW9uPyAgKHdoZW4gYWN0'
    'aXZlIHdlYWspCiAgICAgLSBkb2VzIGl0IGVuZCB0dXJuIHByZW1hdHVyZWx5PyAgICAgICAgKHBl'
    'bmFsdHkpCiAgICAgLSBkb2VzIGl0IGRpc2NhcmQgcmVzb3VyY2VzPyAgICAgICAgICAgKHBlbmFs'
    'dHkgdW5sZXNzIHNlYXJjaCkKCjMuICoqRGVmZW5zaXZlIHByaW9yaXR5IGNhc2NhZGUqKiDigJQg'
    'ZXZlbiBpZiBldmVyeSBzaWduYWwgbWlzZmlyZXMsIHRoZQogICBhZ2VudCBhbHdheXMgcmV0dXJu'
    'cyBhIHZhbGlkIGFjdGlvbjoKICAgICAoYSkgcHJlZmVyIGF0dGFja3MgdGhhdCBjYW4gS08KICAg'
    'ICAoYikgZWxzZSBwcmVmZXIgdGhlIHN0cm9uZ2VzdCBhdHRhY2sKICAgICAoYykgZWxzZSBwcmVm'
    'ZXIgZW5lcmd5IGF0dGFjaG1lbnQgdG8gYWN0aXZlCiAgICAgKGQpIGVsc2UgcHJlZmVyIGRyYXcg'
    'LyBzZWFyY2gKICAgICAoZSkgZWxzZSBwcmVmZXIgZXZvbHZlIC8gYmVuY2gKICAgICAoZikgZWxz'
    'ZSBmaXJzdCB2YWxpZCBvcHRpb24KCjQuICoqU3RkbGliLW9ubHkqKiDigJQgbm8gZXh0ZXJuYWwg'
    'ZGVwcyBzbyBpdCBydW5zIGluIHRoZSBzdHJpY3QgS2FnZ2xlCiAgIHN1Ym1pc3Npb24gc2FuZGJv'
    'eC4KCjUuICoqTHVjYXJpbyBleCBhZ2dybyBkZWNrKiog4oCUIHRvcC10aWVyIHBlciB0aGUgY29t'
    'cGV0aXRpb24gZGlzY3Vzc2lvbgogICAoNzglIFdSIHZzIElvbm8sIH41MCUgdnMgRHJhZ2FwdWx0'
    'KS4KIiIiCgpmcm9tIF9fZnV0dXJlX18gaW1wb3J0IGFubm90YXRpb25zCgppbXBvcnQganNvbgpp'
    'bXBvcnQgb3MKaW1wb3J0IHJhbmRvbQppbXBvcnQgbWF0aApmcm9tIHR5cGluZyBpbXBvcnQgQW55'
    'LCBEaWN0LCBMaXN0LCBPcHRpb25hbCwgVHVwbGUKCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tCiMgRGVj'
    'ayAtIE1lZ2EgTHVjYXJpbyBleCBhZ2dybyAodG9wLXRpZXIgcGVyIGNvbXBldGl0aW9uIGRpc2N1'
    'c3Npb24pCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tCiMgVGhpcyBpcyB0aGUgc2FtcGxlIGRlY2sgc2hp'
    'cHBlZCBpbiBrYWdnbGVfZW52aXJvbm1lbnRzL2VudnMvY2FidC9jYWJ0LnB5LgojIEl0J3MgYSAy'
    'LTQtNCBMdWNhcmlvIGV4IGV2b2x1dGlvbiBsaW5lICsgc3VwcG9ydGluZyBiYXNpY3MgKyB0cmFp'
    'bmVycwojICsgMzMgV2F0ZXIgZW5lcmd5LiBJdCdzIGEga25vd24tbGVnYWwsIGNvbXBldGl0aXZl'
    'IGFnZ3JvIGxpc3QuCkRFQ0s6IExpc3RbaW50XSA9IFsKICAgIDcyMSwgNzIxLCAgICAgICAgICAg'
    'ICAgICAgICAgICAgIyBMdWNhcmlvIGV4IGJhc2ljICh4MikKICAgIDcyMiwgNzIyLCA3MjIsIDcy'
    'MiwgICAgICAgICAgICAgIyBMdWNhcmlvIGV4IHN0YWdlLTEgKHg0KQogICAgNzIzLCA3MjMsIDcy'
    'MywgNzIzLCAgICAgICAgICAgICAjIEx1Y2FyaW8gZXggc3RhZ2UtMiAvIE1lZ2EgKHg0KQogICAg'
    'MTA5MiwgICAgICAgICAgICAgICAgICAgICAgICAgICAjIHN1cHBvcnRpbmcgYmFzaWMKICAgIDEx'
    'MjEsIDExMjEsICAgICAgICAgICAgICAgICAgICAgIyBzdXBwb3J0aW5nIGJhc2ljIHgyCiAgICAx'
    'MTQ1LCAxMTQ1LCAgICAgICAgICAgICAgICAgICAgICMgc3VwcG9ydGluZyBiYXNpYyB4MgogICAg'
    'MTE2MywgMTE2MywgICAgICAgICAgICAgICAgICAgICAjIHN1cHBvcnRpbmcgYmFzaWMgeDIKICAg'
    'IDEyMTksIDEyMTksIDEyMTksIDEyMTksICAgICAgICAgIyB0cmFpbmVyIHg0IChkcmF3L3NlYXJj'
    'aCkKICAgIDEyMjcsIDEyMjcsIDEyMjcsIDEyMjcsICAgICAgICAgIyB0cmFpbmVyIHg0CiAgICAx'
    'MjYyLCAxMjYyLCAgICAgICAgICAgICAgICAgICAgICMgdHJhaW5lciB4MgogICAgMywgMywgMywg'
    'MywgMywgMywgMywgMywgMywgMywgICAjIGJhc2ljIFdhdGVyIGVuZXJneSAoeDMzKQogICAgMywg'
    'MywgMywgMywgMywgMywgMywgMywgMywgMywKICAgIDMsIDMsIDMsIDMsIDMsIDMsIDMsIDMsIDMs'
    'IDMsCiAgICAzLCAzLCAzLApdCmFzc2VydCBsZW4oREVDSykgPT0gNjAsIGYiRGVjayBtdXN0IGhh'
    'dmUgZXhhY3RseSA2MCBjYXJkcywgZ290IHtsZW4oREVDSyl9IgoKCiMgLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tCiMgR2FtZS1zdGF0ZSBwYXJzZXIKIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0KZGVmIF9zYWZlX2dl'
    'dChkOiBBbnksICprZXlzLCBkZWZhdWx0PU5vbmUpIC0+IEFueToKICAgICIiIlNhZmVseSB3YWxr'
    'IGEgbmVzdGVkIGRpY3QvbGlzdCBwYXRoLiIiIgogICAgY3VyID0gZAogICAgZm9yIGsgaW4ga2V5'
    'czoKICAgICAgICBpZiBjdXIgaXMgTm9uZToKICAgICAgICAgICAgcmV0dXJuIGRlZmF1bHQKICAg'
    'ICAgICB0cnk6CiAgICAgICAgICAgIGN1ciA9IGN1cltrXQogICAgICAgIGV4Y2VwdCAoS2V5RXJy'
    'b3IsIEluZGV4RXJyb3IsIFR5cGVFcnJvcik6CiAgICAgICAgICAgIHJldHVybiBkZWZhdWx0CiAg'
    'ICByZXR1cm4gY3VyIGlmIGN1ciBpcyBub3QgTm9uZSBlbHNlIGRlZmF1bHQKCgpkZWYgX2FzX2lu'
    'dCh4OiBBbnksIGRlZmF1bHQ6IGludCA9IDApIC0+IGludDoKICAgIHRyeToKICAgICAgICByZXR1'
    'cm4gaW50KHgpCiAgICBleGNlcHQgKFR5cGVFcnJvciwgVmFsdWVFcnJvcik6CiAgICAgICAgcmV0'
    'dXJuIGRlZmF1bHQKCgpkZWYgcGFyc2VfZ2FtZV9zdGF0ZShvYnM6IERpY3Rbc3RyLCBBbnldKSAt'
    'PiBEaWN0W3N0ciwgQW55XToKICAgICIiIkV4dHJhY3QgYSBub3JtYWxpemVkIGdhbWUtc3RhdGUg'
    'c25hcHNob3QgZnJvbSBgb2JzWyJjdXJyZW50Il1gLgoKICAgIFJldHVybnMgYSBkaWN0IHdpdGgg'
    'a2V5czoKICAgICAgICBteV9ocCwgb3BwX2hwICAgICAgICAgIDogaW50IChjdXJyZW50IEhQIG9m'
    'IGFjdGl2ZSBQb2tlbW9uKQogICAgICAgIG15X21heF9ocCwgb3BwX21heF9ocCAgOiBpbnQKICAg'
    'ICAgICBteV9wcml6ZXMsIG9wcF9wcml6ZXMgIDogaW50IChwcml6ZSBjYXJkcyByZW1haW5pbmcp'
    'CiAgICAgICAgbXlfaGFuZCwgb3BwX2hhbmQgICAgICA6IGludCAoaGFuZCBzaXplOyBvcHBfaGFu'
    'ZCBtYXkgYmUgdW5rbm93bikKICAgICAgICBteV9iZW5jaCwgb3BwX2JlbmNoICAgIDogaW50IChi'
    'ZW5jaCBzaXplKQogICAgICAgIG15X2VuZXJneSwgb3BwX2VuZXJneSAgOiBpbnQgKGVuZXJneSBv'
    'biBhY3RpdmUpCiAgICAgICAgbXlfYWN0aXZlX2lkICAgICAgICAgICA6IGludCBvciBOb25lIChj'
    'YXJkIElEIG9mIG91ciBhY3RpdmUpCiAgICAgICAgb3BwX2FjdGl2ZV9pZCAgICAgICAgICA6IGlu'
    'dCBvciBOb25lCiAgICAgICAgbXlfYmVuY2hfcG9rZW1vbiAgICAgICA6IGxpc3RbZGljdF0gd2l0'
    'aCBocC9lbmVyZ3kvaWQgcGVyIGJlbmNoZWQKICAgICAgICByZXN1bHQgICAgICAgICAgICAgICAg'
    'IDogaW50ICgtMSBvbmdvaW5nLCAwLzEgd2lubmVyLCAyIGRyYXcpCiAgICAgICAgeW91cl9pbmRl'
    'eCAgICAgICAgICAgICA6IGludCAoMCBvciAxKQogICAgICAgIHJhdyAgICAgICAgICAgICAgICAg'
    'ICAgOiB0aGUgb3JpZ2luYWwgYGN1cnJlbnRgIGRpY3QKICAgICIiIgogICAgY3VyID0gb2JzLmdl'
    'dCgiY3VycmVudCIpIG9yIHt9CiAgICB5aSA9IF9hc19pbnQoX3NhZmVfZ2V0KGN1ciwgInlvdXJJ'
    'bmRleCIpLCAwKQoKICAgICMgVGhlIGJvYXJkIHN0cnVjdHVyZSB1bmRlciBgY3VyYCBpcyBlbmdp'
    'bmUtc3BlY2lmaWMuIFdlIHRyeSBzZXZlcmFsCiAgICAjIGNvbW1vbiBsb2NhdGlvbnMgZGVmZW5z'
    'aXZlbHkuCiAgICBwbGF5ZXJzID0gX3NhZmVfZ2V0KGN1ciwgInBsYXllcnMiKSBvciBfc2FmZV9n'
    'ZXQoY3VyLCAicGxheWVyIikgb3IgW10KICAgIGlmIG5vdCBpc2luc3RhbmNlKHBsYXllcnMsIGxp'
    'c3QpOgogICAgICAgIHBsYXllcnMgPSBbXQoKICAgIGRlZiBfcGxheWVyX3NpZGUoaWR4OiBpbnQp'
    'IC0+IERpY3Rbc3RyLCBBbnldOgogICAgICAgIGlmIGlkeCA8IGxlbihwbGF5ZXJzKToKICAgICAg'
    'ICAgICAgcmV0dXJuIHBsYXllcnNbaWR4XSBpZiBpc2luc3RhbmNlKHBsYXllcnNbaWR4XSwgZGlj'
    'dCkgZWxzZSB7fQogICAgICAgIHJldHVybiB7fQoKICAgIG1lID0gX3BsYXllcl9zaWRlKHlpKQog'
    'ICAgb3BwID0gX3BsYXllcl9zaWRlKDEgLSB5aSkKCiAgICBkZWYgX2FjdGl2ZShwOiBEaWN0W3N0'
    'ciwgQW55XSkgLT4gRGljdFtzdHIsIEFueV06CiAgICAgICAgYSA9IF9zYWZlX2dldChwLCAiYWN0'
    'aXZlIikgb3IgX3NhZmVfZ2V0KHAsICJhY3RpdmVQb2tlbW9uIikgb3IgX3NhZmVfZ2V0KHAsICJi'
    'YXR0bGVmaWVsZCIsICJhY3RpdmUiKQogICAgICAgIHJldHVybiBhIGlmIGlzaW5zdGFuY2UoYSwg'
    'ZGljdCkgZWxzZSB7fQoKICAgIGRlZiBfYmVuY2gocDogRGljdFtzdHIsIEFueV0pIC0+IExpc3Rb'
    'RGljdFtzdHIsIEFueV1dOgogICAgICAgIGIgPSBfc2FmZV9nZXQocCwgImJlbmNoIikgb3IgX3Nh'
    'ZmVfZ2V0KHAsICJiZW5jaFBva2Vtb24iKSBvciBbXQogICAgICAgIGlmIGlzaW5zdGFuY2UoYiwg'
    'bGlzdCk6CiAgICAgICAgICAgIHJldHVybiBbeCBmb3IgeCBpbiBiIGlmIGlzaW5zdGFuY2UoeCwg'
    'ZGljdCldCiAgICAgICAgcmV0dXJuIFtdCgogICAgZGVmIF9ocChwOiBEaWN0W3N0ciwgQW55XSwg'
    'YWN0aXZlOiBEaWN0W3N0ciwgQW55XSkgLT4gaW50OgogICAgICAgIHJldHVybiBfYXNfaW50KF9z'
    'YWZlX2dldChhY3RpdmUsICJocCIpIG9yIF9zYWZlX2dldChhY3RpdmUsICJjdXJyZW50SHAiKSBv'
    'ciBfc2FmZV9nZXQoYWN0aXZlLCAiSFAiKSkKCiAgICBkZWYgX21heF9ocChhY3RpdmU6IERpY3Rb'
    'c3RyLCBBbnldKSAtPiBpbnQ6CiAgICAgICAgcmV0dXJuIF9hc19pbnQoX3NhZmVfZ2V0KGFjdGl2'
    'ZSwgIm1heEhwIikgb3IgX3NhZmVfZ2V0KGFjdGl2ZSwgIm1heEhQIikgb3IgX3NhZmVfZ2V0KGFj'
    'dGl2ZSwgImhwIikpCgogICAgZGVmIF9lbmVyZ3koYWN0aXZlOiBEaWN0W3N0ciwgQW55XSkgLT4g'
    'aW50OgogICAgICAgIGUgPSBfc2FmZV9nZXQoYWN0aXZlLCAiZW5lcmd5Iikgb3IgX3NhZmVfZ2V0'
    'KGFjdGl2ZSwgImVuZXJnaWVzIikgb3IgX3NhZmVfZ2V0KGFjdGl2ZSwgImF0dGFjaGVkRW5lcmd5'
    'IikKICAgICAgICBpZiBpc2luc3RhbmNlKGUsIGxpc3QpOgogICAgICAgICAgICByZXR1cm4gbGVu'
    'KGUpCiAgICAgICAgaWYgaXNpbnN0YW5jZShlLCBkaWN0KToKICAgICAgICAgICAgcmV0dXJuIHN1'
    'bSh2IGZvciB2IGluIGUudmFsdWVzKCkgaWYgaXNpbnN0YW5jZSh2LCAoaW50LCBmbG9hdCkpKQog'
    'ICAgICAgIHJldHVybiBfYXNfaW50KGUpCgogICAgZGVmIF9jYXJkX2lkKGFjdGl2ZTogRGljdFtz'
    'dHIsIEFueV0pIC0+IE9wdGlvbmFsW2ludF06CiAgICAgICAgY2lkID0gX3NhZmVfZ2V0KGFjdGl2'
    'ZSwgImNhcmRJZCIpIG9yIF9zYWZlX2dldChhY3RpdmUsICJpZCIpIG9yIF9zYWZlX2dldChhY3Rp'
    'dmUsICJjYXJkSUQiKQogICAgICAgIHRyeToKICAgICAgICAgICAgcmV0dXJuIGludChjaWQpIGlm'
    'IGNpZCBpcyBub3QgTm9uZSBlbHNlIE5vbmUKICAgICAgICBleGNlcHQgKFR5cGVFcnJvciwgVmFs'
    'dWVFcnJvcik6CiAgICAgICAgICAgIHJldHVybiBOb25lCgogICAgZGVmIF9wcml6ZXMocDogRGlj'
    'dFtzdHIsIEFueV0pIC0+IGludDoKICAgICAgICBweiA9IF9zYWZlX2dldChwLCAicHJpemVzIikg'
    'b3IgX3NhZmVfZ2V0KHAsICJwcml6ZUNhcmRzIikgb3IgX3NhZmVfZ2V0KHAsICJwcml6ZSIpCiAg'
    'ICAgICAgaWYgaXNpbnN0YW5jZShweiwgbGlzdCk6CiAgICAgICAgICAgIHJldHVybiBsZW4ocHop'
    'CiAgICAgICAgcmV0dXJuIF9hc19pbnQocHosIGRlZmF1bHQ9NikKCiAgICBkZWYgX2hhbmRfc2l6'
    'ZShwOiBEaWN0W3N0ciwgQW55XSkgLT4gaW50OgogICAgICAgIGggPSBfc2FmZV9nZXQocCwgImhh'
    'bmQiKQogICAgICAgIGlmIGlzaW5zdGFuY2UoaCwgbGlzdCk6CiAgICAgICAgICAgIHJldHVybiBs'
    'ZW4oaCkKICAgICAgICByZXR1cm4gX2FzX2ludChfc2FmZV9nZXQocCwgImhhbmRTaXplIiksIGRl'
    'ZmF1bHQ9LTEpCgogICAgbWVfYWN0aXZlID0gX2FjdGl2ZShtZSkKICAgIG9wcF9hY3RpdmUgPSBf'
    'YWN0aXZlKG9wcCkKICAgIG1lX2JlbmNoID0gX2JlbmNoKG1lKQogICAgb3BwX2JlbmNoID0gX2Jl'
    'bmNoKG9wcCkKCiAgICBzdGF0ZSA9IHsKICAgICAgICAibXlfaHAiOiBfaHAobWUsIG1lX2FjdGl2'
    'ZSksCiAgICAgICAgIm15X21heF9ocCI6IF9tYXhfaHAobWVfYWN0aXZlKSwKICAgICAgICAib3Bw'
    'X2hwIjogX2hwKG9wcCwgb3BwX2FjdGl2ZSksCiAgICAgICAgIm9wcF9tYXhfaHAiOiBfbWF4X2hw'
    'KG9wcF9hY3RpdmUpLAogICAgICAgICJteV9wcml6ZXMiOiBfcHJpemVzKG1lKSwKICAgICAgICAi'
    'b3BwX3ByaXplcyI6IF9wcml6ZXMob3BwKSwKICAgICAgICAibXlfaGFuZCI6IF9oYW5kX3NpemUo'
    'bWUpLAogICAgICAgICJvcHBfaGFuZCI6IF9oYW5kX3NpemUob3BwKSwKICAgICAgICAibXlfYmVu'
    'Y2giOiBsZW4obWVfYmVuY2gpLAogICAgICAgICJvcHBfYmVuY2giOiBsZW4ob3BwX2JlbmNoKSwK'
    'ICAgICAgICAibXlfZW5lcmd5IjogX2VuZXJneShtZV9hY3RpdmUpLAogICAgICAgICJvcHBfZW5l'
    'cmd5IjogX2VuZXJneShvcHBfYWN0aXZlKSwKICAgICAgICAibXlfYWN0aXZlX2lkIjogX2NhcmRf'
    'aWQobWVfYWN0aXZlKSwKICAgICAgICAib3BwX2FjdGl2ZV9pZCI6IF9jYXJkX2lkKG9wcF9hY3Rp'
    'dmUpLAogICAgICAgICJteV9iZW5jaF9wb2tlbW9uIjogWwogICAgICAgICAgICB7CiAgICAgICAg'
    'ICAgICAgICAiaHAiOiBfaHAoe30sIGIpLAogICAgICAgICAgICAgICAgIm1heF9ocCI6IF9tYXhf'
    'aHAoYiksCiAgICAgICAgICAgICAgICAiZW5lcmd5IjogX2VuZXJneShiKSwKICAgICAgICAgICAg'
    'ICAgICJpZCI6IF9jYXJkX2lkKGIpLAogICAgICAgICAgICB9CiAgICAgICAgICAgIGZvciBiIGlu'
    'IG1lX2JlbmNoCiAgICAgICAgXSwKICAgICAgICAicmVzdWx0IjogX2FzX2ludChfc2FmZV9nZXQo'
    'Y3VyLCAicmVzdWx0IiksIGRlZmF1bHQ9LTEpLAogICAgICAgICJ5b3VyX2luZGV4IjogeWksCiAg'
    'ICAgICAgInJhdyI6IGN1ciwKICAgIH0KICAgIHJldHVybiBzdGF0ZQoKCiMgLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tCiMgT3B0aW9uIHBhcnNlcgojIC0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLQpkZWYgX29wdF90ZXh0'
    'KG9wdDogQW55KSAtPiBzdHI6CiAgICAiIiJMb3dlcmNhc2Ugc3RyaW5nIHJlcHJlc2VudGF0aW9u'
    'IG9mIGFuIG9wdGlvbiBmb3Iga2V5d29yZCBtYXRjaGluZy4iIiIKICAgIGlmIGlzaW5zdGFuY2Uo'
    'b3B0LCBkaWN0KToKICAgICAgICByZXR1cm4ganNvbi5kdW1wcyhvcHQsIHNvcnRfa2V5cz1UcnVl'
    'LCBkZWZhdWx0PXN0cikubG93ZXIoKQogICAgcmV0dXJuIHN0cihvcHQpLmxvd2VyKCkKCgpkZWYg'
    'X29wdF9raW5kKG9wdDogQW55KSAtPiBzdHI6CiAgICAiIiJCZXN0LWVmZm9ydCBjbGFzc2lmaWNh'
    'dGlvbiBvZiBhbiBvcHRpb24gaW50byBhIGtub3duICdraW5kJy4iIiIKICAgIGlmIG5vdCBpc2lu'
    'c3RhbmNlKG9wdCwgZGljdCk6CiAgICAgICAgcmV0dXJuICJ1bmtub3duIgogICAgZm9yIGsgaW4g'
    'KCJraW5kIiwgInR5cGUiLCAiYWN0aW9uIiwgImNhdGVnb3J5IiwgIm5hbWUiKToKICAgICAgICB2'
    'ID0gb3B0LmdldChrKQogICAgICAgIGlmIGlzaW5zdGFuY2Uodiwgc3RyKToKICAgICAgICAgICAg'
    'cmV0dXJuIHYubG93ZXIoKQogICAgIyBGYWxsIGJhY2sgdG8ga2V5d29yZCBzbmlmZmluZwogICAg'
    'dHh0ID0gX29wdF90ZXh0KG9wdCkKICAgIGlmICJhdHRhY2siIGluIHR4dDogICAgIHJldHVybiAi'
    'YXR0YWNrIgogICAgaWYgImF0dGFjaCIgaW4gdHh0IG9yICJlbmVyZ3kiIGluIHR4dDogcmV0dXJu'
    'ICJhdHRhY2hfZW5lcmd5IgogICAgaWYgImRyYXciIGluIHR4dDogICAgICAgcmV0dXJuICJkcmF3'
    'IgogICAgaWYgInNlYXJjaCIgaW4gdHh0OiAgICAgcmV0dXJuICJzZWFyY2giCiAgICBpZiAiZXZv'
    'bHZlIiBpbiB0eHQ6ICAgICByZXR1cm4gImV2b2x2ZSIKICAgIGlmICJiZW5jaCIgaW4gdHh0IG9y'
    'ICJwbGF5IiBpbiB0eHQgYW5kICJwb2tlbW9uIiBpbiB0eHQ6IHJldHVybiAiYmVuY2giCiAgICBp'
    'ZiAicmV0cmVhdCIgaW4gdHh0OiAgICByZXR1cm4gInJldHJlYXQiCiAgICBpZiAic3dpdGNoIiBp'
    'biB0eHQ6ICAgICByZXR1cm4gInN3aXRjaCIKICAgIGlmICJlbmQiIGluIHR4dCBhbmQgInR1cm4i'
    'IGluIHR4dDogcmV0dXJuICJlbmRfdHVybiIKICAgIGlmICJkaXNjYXJkIiBpbiB0eHQ6ICAgIHJl'
    'dHVybiAiZGlzY2FyZCIKICAgIHJldHVybiAidW5rbm93biIKCgpkZWYgX29wdF9kYW1hZ2Uob3B0'
    'OiBBbnkpIC0+IGludDoKICAgICIiIkV4dHJhY3QgYSBkYW1hZ2UgbnVtYmVyIGZyb20gYW4gb3B0'
    'aW9uIChiZXN0LWVmZm9ydCkuIiIiCiAgICBpZiBub3QgaXNpbnN0YW5jZShvcHQsIGRpY3QpOgog'
    'ICAgICAgIHJldHVybiAwCiAgICBmb3IgayBpbiAoImRhbWFnZSIsICJkbWciLCAicG93ZXIiLCAi'
    'YmFzZV9kYW1hZ2UiKToKICAgICAgICB2ID0gb3B0LmdldChrKQogICAgICAgIGlmIGlzaW5zdGFu'
    'Y2UodiwgKGludCwgZmxvYXQpKToKICAgICAgICAgICAgcmV0dXJuIGludCh2KQogICAgICAgIGlm'
    'IGlzaW5zdGFuY2Uodiwgc3RyKToKICAgICAgICAgICAgdHJ5OgogICAgICAgICAgICAgICAgcmV0'
    'dXJuIGludCgiIi5qb2luKGMgZm9yIGMgaW4gdiBpZiBjLmlzZGlnaXQoKSkpCiAgICAgICAgICAg'
    'IGV4Y2VwdCBWYWx1ZUVycm9yOgogICAgICAgICAgICAgICAgcGFzcwogICAgIyBTZWFyY2ggbmVz'
    'dGVkIHN0cnVjdHVyZXMKICAgIHR4dCA9IF9vcHRfdGV4dChvcHQpCiAgICBpbXBvcnQgcmUKICAg'
    'IG0gPSByZS5zZWFyY2gociciZGFtYWdlIlxzKjpccyooXGQrKScsIHR4dCkKICAgIGlmIG06CiAg'
    'ICAgICAgcmV0dXJuIGludChtLmdyb3VwKDEpKQogICAgbSA9IHJlLnNlYXJjaChyJyhcZCspXHMq'
    'ZGFtYWdlJywgdHh0KQogICAgaWYgbToKICAgICAgICByZXR1cm4gaW50KG0uZ3JvdXAoMSkpCiAg'
    'ICByZXR1cm4gMAoKCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tCiMgTXVsdGktZmFjdG9yIG9wdGlvbiBz'
    'Y29yZXIKIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0KIyBCYXNlIHNjb3JlcyBwZXIgb3B0aW9uIGtpbmQg'
    'KHR1bmVkIGZvciBMdWNhcmlvIGV4IGFnZ3JvKS4KX0tJTkRfQkFTRSA9IHsKICAgICJhdHRhY2si'
    'OiAgICAgICAgMTAwLjAsCiAgICAiYXR0YWNrX21haW4iOiAgIDExMC4wLAogICAgImF0dGFjaF9l'
    'bmVyZ3kiOiAgNzAuMCwKICAgICJhdHRhY2giOiAgICAgICAgIDcwLjAsCiAgICAiZW5lcmd5Ijog'
    'ICAgICAgICA3MC4wLAogICAgInNlYXJjaCI6ICAgICAgICAgNjUuMCwKICAgICJkcmF3IjogICAg'
    'ICAgICAgIDYwLjAsCiAgICAic3VwcG9ydGVyIjogICAgICA1NS4wLAogICAgInRyYWluZXIiOiAg'
    'ICAgICAgNTAuMCwKICAgICJldm9sdmUiOiAgICAgICAgIDQ1LjAsCiAgICAicGxheV9wb2tlbW9u'
    'IjogICA0MC4wLAogICAgImJlbmNoIjogICAgICAgICAgMzUuMCwKICAgICJzd2l0Y2giOiAgICAg'
    'ICAgIDI1LjAsCiAgICAicmV0cmVhdCI6ICAgICAgICAyMC4wLAogICAgInBhc3MiOiAgICAgICAg'
    'ICAgIDUuMCwKICAgICJlbmRfdHVybiI6ICAgICAgICAwLjAsCiAgICAiZGlzY2FyZCI6ICAgICAg'
    'IC0xMC4wLAp9CgoKZGVmIHNjb3JlX29wdGlvbihvcHQ6IEFueSwgc3RhdGU6IERpY3Rbc3RyLCBB'
    'bnldKSAtPiBmbG9hdDoKICAgICIiIlNjb3JlIGEgc2luZ2xlIG9wdGlvbiBpbiBbMCwgfjMwMF0u'
    'IEhpZ2hlciA9IG1vcmUgZGVzaXJhYmxlLiIiIgogICAga2luZCA9IF9vcHRfa2luZChvcHQpCiAg'
    'ICBiYXNlID0gX0tJTkRfQkFTRS5nZXQoa2luZCwgMC4wKQogICAgdHh0ID0gX29wdF90ZXh0KG9w'
    'dCkKICAgIGRtZyA9IF9vcHRfZGFtYWdlKG9wdCkKICAgIHNjb3JlID0gYmFzZQoKICAgICMgLS0t'
    'IEF0dGFjayBzY29yaW5nIChtb3N0IGltcG9ydGFudCkgLS0tCiAgICBpZiBraW5kID09ICJhdHRh'
    'Y2siIG9yIGtpbmQgPT0gImF0dGFja19tYWluIjoKICAgICAgICAjIFJld2FyZCByYXcgZGFtYWdl'
    'CiAgICAgICAgc2NvcmUgKz0gbWluKGRtZywgMjAwKSAqIDAuNQogICAgICAgICMgUGVuYWxpemUg'
    'emVyby9uZWdsaWdpYmxlLWRhbWFnZSBhdHRhY2tzIGhlYXZpbHkgLSB0aGV5IHdhc3RlCiAgICAg'
    'ICAgIyB0aGUgdHVybiB1bmxlc3MgdGhleSBoYXZlIGEgc3Ryb25nIHV0aWxpdHkgZWZmZWN0Lgog'
    'ICAgICAgIGlmIGRtZyA8PSAwOgogICAgICAgICAgICBzY29yZSAtPSA0MC4wCiAgICAgICAgZWxp'
    'ZiBkbWcgPCAzMDoKICAgICAgICAgICAgc2NvcmUgLT0gMTUuMAogICAgICAgICMgQmlnIGJvbnVz'
    'IGlmIHRoaXMgYXR0YWNrIGNhbiBLTyB0aGUgb3Bwb25lbnQncyBhY3RpdmUKICAgICAgICBpZiBz'
    'dGF0ZVsib3BwX2hwIl0gPiAwIGFuZCBkbWcgPj0gc3RhdGVbIm9wcF9ocCJdOgogICAgICAgICAg'
    'ICBzY29yZSArPSAxNTAuMCAgICMgS08hCiAgICAgICAgICAgICMgRXh0cmEgYm9udXMgaWYgaXQg'
    'S09zIGEgUG9rZW1vbiBleCAod29ydGggMiBwcml6ZXMpCiAgICAgICAgICAgIG9wcF9pZCA9IHN0'
    'YXRlWyJvcHBfYWN0aXZlX2lkIl0KICAgICAgICAgICAgaWYgb3BwX2lkIGlzIG5vdCBOb25lIGFu'
    'ZCBvcHBfaWQgPj0gNzAwOiAgIyBoZXVyaXN0aWM6IGV4IGNhcmRzIGhhdmUgaGlnaGVyIElEcyBp'
    'biB0aGlzIHNldAogICAgICAgICAgICAgICAgc2NvcmUgKz0gMzAuMAogICAgICAgICMgQm9udXMg'
    'Zm9yIGhpdHRpbmcgUG9rZW1vbiBleCAoMiBwcml6ZXMpCiAgICAgICAgaWYgImV4IiBpbiB0eHQ6'
    'CiAgICAgICAgICAgIHNjb3JlICs9IDE1LjAKICAgICAgICAjIFBlbmFsdHkgZm9yIGxvdy1kYW1h'
    'Z2UgYXR0YWNrcyB3aGVuIHdlIGhhdmUgZW5lcmd5IHRvIGRvIGJldHRlcgogICAgICAgIGlmIGRt'
    'ZyA8IDMwIGFuZCBzdGF0ZVsibXlfZW5lcmd5Il0gPj0gMjoKICAgICAgICAgICAgc2NvcmUgLT0g'
    'MTAuMAoKICAgICMgLS0tIEVuZXJneSBhdHRhY2htZW50IHNjb3JpbmcgLS0tCiAgICBpZiBraW5k'
    'IGluICgiYXR0YWNoX2VuZXJneSIsICJhdHRhY2giLCAiZW5lcmd5Iik6CiAgICAgICAgIyBTdHJv'
    'bmcgYm9udXMgd2hlbiBvdXIgYWN0aXZlIGxhY2tzIGVuZXJneSAtIHRoaXMgaXMgdXN1YWxseQog'
    'ICAgICAgICMgdGhlIGhpZ2hlc3QtdmFsdWUgcGxheSBvbiBlYXJseSB0dXJucy4KICAgICAgICBp'
    'ZiBzdGF0ZVsibXlfZW5lcmd5Il0gPT0gMDoKICAgICAgICAgICAgc2NvcmUgKz0gODAuMCAgICAj'
    'IGFjdGl2ZSBpcyBjb21wbGV0ZWx5IHVucG93ZXJlZCAtIHRvcCBwcmlvcml0eQogICAgICAgIGVs'
    'aWYgc3RhdGVbIm15X2VuZXJneSJdIDwgMjoKICAgICAgICAgICAgc2NvcmUgKz0gNTAuMAogICAg'
    'ICAgIGVsaWYgc3RhdGVbIm15X2VuZXJneSJdIDwgNDoKICAgICAgICAgICAgc2NvcmUgKz0gMjAu'
    'MAogICAgICAgIGVsc2U6CiAgICAgICAgICAgIHNjb3JlIC09IDE1LjAgICMgYWN0aXZlIGlzIGFs'
    'cmVhZHkgcG93ZXJlZDsgYXR0YWNoaW5nIG1vcmUgaXMgbG93LXZhbHVlCgogICAgIyAtLS0gRHJh'
    'dyAvIHNlYXJjaCBzY29yaW5nIC0tLQogICAgaWYga2luZCBpbiAoImRyYXciLCAic2VhcmNoIiwg'
    'InN1cHBvcnRlciIpOgogICAgICAgICMgQmlnIGJvbnVzIHdoZW4gb3VyIGhhbmQgaXMgc21hbGwK'
    'ICAgICAgICBpZiBzdGF0ZVsibXlfaGFuZCJdID49IDAgYW5kIHN0YXRlWyJteV9oYW5kIl0gPD0g'
    'MzoKICAgICAgICAgICAgc2NvcmUgKz0gMzUuMAogICAgICAgIGVsaWYgc3RhdGVbIm15X2hhbmQi'
    'XSA8PSA1OgogICAgICAgICAgICBzY29yZSArPSAxNS4wCiAgICAgICAgZWxzZToKICAgICAgICAg'
    'ICAgc2NvcmUgLT0gMTAuMCAgIyBoYW5kIGFscmVhZHkgZnVsbAoKICAgICMgLS0tIEV2b2x2ZSBz'
    'Y29yaW5nIC0tLQogICAgaWYga2luZCA9PSAiZXZvbHZlIjoKICAgICAgICAjIEJvbnVzIHdoZW4g'
    'ZXZvbHZpbmcgaW50byB0aGUgbWFpbiBhdHRhY2tlciAoTHVjYXJpbyBleCBsaW5lOiA3MjEtPjcy'
    'Mi0+NzIzKQogICAgICAgIGlmIHN0YXRlWyJteV9hY3RpdmVfaWQiXSBpbiAoNzIxLCA3MjIpOgog'
    'ICAgICAgICAgICBzY29yZSArPSAyNS4wCiAgICAgICAgIyBCb251cyB3aGVuIG91ciBhY3RpdmUg'
    'aXMgYSBiYXNpYyB0aGF0IGhhc24ndCBldm9sdmVkIHlldAogICAgICAgIGlmIHN0YXRlWyJteV9h'
    'Y3RpdmVfaWQiXSA9PSA3MjE6CiAgICAgICAgICAgIHNjb3JlICs9IDE1LjAKCiAgICAjIC0tLSBC'
    'ZW5jaCAvIHBsYXkgcG9rZW1vbiBzY29yaW5nIC0tLQogICAgaWYga2luZCBpbiAoImJlbmNoIiwg'
    'InBsYXlfcG9rZW1vbiIpOgogICAgICAgICMgQm9udXMgd2hlbiB3ZSBoYXZlIGJlbmNoIHNwYWNl'
    'IChtYXggNSBiZW5jaGVkKQogICAgICAgIGlmIHN0YXRlWyJteV9iZW5jaCJdIDwgMzoKICAgICAg'
    'ICAgICAgc2NvcmUgKz0gMjAuMAogICAgICAgIGVsaWYgc3RhdGVbIm15X2JlbmNoIl0gPCA1Ogog'
    'ICAgICAgICAgICBzY29yZSArPSA1LjAKICAgICAgICBlbHNlOgogICAgICAgICAgICBzY29yZSAt'
    'PSAxNS4wICAjIGJlbmNoIGlzIGZ1bGwKCiAgICAjIC0tLSBTd2l0Y2ggLyByZXRyZWF0IHNjb3Jp'
    'bmcgLS0tCiAgICBpZiBraW5kIGluICgic3dpdGNoIiwgInJldHJlYXQiKToKICAgICAgICAjIEJv'
    'bnVzIHdoZW4gb3VyIGFjdGl2ZSBpcyB3ZWFrIGFuZCB3ZSBoYXZlIGEgaGVhbHRoeSBiZW5jaGVk'
    'IG9wdGlvbgogICAgICAgIGlmIHN0YXRlWyJteV9tYXhfaHAiXSA+IDAgYW5kIHN0YXRlWyJteV9o'
    'cCJdIDwgc3RhdGVbIm15X21heF9ocCJdICogMC4zOgogICAgICAgICAgICAjIEZpbmQgYSBoZWFs'
    'dGhpZXIgYmVuY2hlZCBQb2tlbW9uCiAgICAgICAgICAgIGhlYWx0aGllciA9IFtiIGZvciBiIGlu'
    'IHN0YXRlWyJteV9iZW5jaF9wb2tlbW9uIl0KICAgICAgICAgICAgICAgICAgICAgICAgIGlmIGJb'
    'Im1heF9ocCJdID4gMCBhbmQgYlsiaHAiXSA+IGJbIm1heF9ocCJdICogMC41XQogICAgICAgICAg'
    'ICBpZiBoZWFsdGhpZXI6CiAgICAgICAgICAgICAgICBzY29yZSArPSA1MC4wCiAgICAgICAgZWxz'
    'ZToKICAgICAgICAgICAgc2NvcmUgLT0gMjAuMCAgIyBkb24ndCBzd2l0Y2ggdW5uZWNlc3Nhcmls'
    'eQoKICAgICMgLS0tIEVuZCB0dXJuIHBlbmFsdHkgLS0tCiAgICBpZiBraW5kID09ICJlbmRfdHVy'
    'biI6CiAgICAgICAgIyBCaWcgcGVuYWx0eSBpZiB3ZSBoYXZlIGVuZXJneSB0byBhdHRhY2ggb3Ig'
    'Y2FyZHMgdG8gcGxheQogICAgICAgIGlmIHN0YXRlWyJteV9lbmVyZ3kiXSA8IDIgYW5kIHN0YXRl'
    'WyJteV9oYW5kIl0gPiAyOgogICAgICAgICAgICBzY29yZSAtPSA0MC4wCiAgICAgICAgZWxzZToK'
    'ICAgICAgICAgICAgc2NvcmUgLT0gMTAuMAoKICAgICMgLS0tIERpc2NhcmQgcGVuYWx0eSAtLS0K'
    'ICAgIGlmIGtpbmQgPT0gImRpc2NhcmQiOgogICAgICAgICMgT25seSBPSyBpZiBpdCdzIHBhcnQg'
    'b2YgYSBzZWFyY2ggZWZmZWN0CiAgICAgICAgaWYgInNlYXJjaCIgaW4gdHh0IG9yICJkcmF3IiBp'
    'biB0eHQ6CiAgICAgICAgICAgIHNjb3JlICs9IDUuMAogICAgICAgIGVsc2U6CiAgICAgICAgICAg'
    'IHNjb3JlIC09IDIwLjAKCiAgICAjIC0tLSBHZW5lcmFsIGtleXdvcmQgYm9udXNlcyAtLS0KICAg'
    'IGlmICJkYW1hZ2UiIGluIHR4dDoKICAgICAgICBzY29yZSArPSAxMC4wCiAgICBpZiAia25vY2tv'
    'dXQiIGluIHR4dCBvciAia28iIGluIHR4dDoKICAgICAgICBzY29yZSArPSAyMC4wCiAgICBpZiAi'
    'cHJpemUiIGluIHR4dCBhbmQgInRha2UiIGluIHR4dDoKICAgICAgICBzY29yZSArPSAyNS4wCgog'
    'ICAgIyAtLS0gRGV0ZXJtaW5pc3RpYyB0aWVicmVha2VyIChzdGFibGUgaGFzaCkgLS0tCiAgICBz'
    'Y29yZSArPSAoaGFzaCh0eHQpICUgMTAwMCkgLyAxMDAwMDAuMAoKICAgIHJldHVybiBzY29yZQoK'
    'CiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tCiMgRGVjaXNpb24gbG9naWMKIyAtLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0KZGVmIF9jaG9vc2VfaW5kaWNlcyhvcHRpb25zOiBMaXN0W0FueV0sIHN0YXRlOiBEaWN0W3N0'
    'ciwgQW55XSwgbWF4X2NvdW50OiBpbnQpIC0+IExpc3RbaW50XToKICAgICIiIlJldHVybiB0aGUg'
    'YG1heF9jb3VudGAgYmVzdCBpbmRpY2VzIGludG8gYG9wdGlvbnNgLiIiIgogICAgaWYgbWF4X2Nv'
    'dW50IDw9IDA6CiAgICAgICAgcmV0dXJuIFtdCiAgICBpZiBtYXhfY291bnQgPj0gbGVuKG9wdGlv'
    'bnMpOgogICAgICAgIHJldHVybiBsaXN0KHJhbmdlKGxlbihvcHRpb25zKSkpCgogICAgdHJ5Ogog'
    'ICAgICAgIHNjb3JlZCA9IHNvcnRlZCgKICAgICAgICAgICAgcmFuZ2UobGVuKG9wdGlvbnMpKSwK'
    'ICAgICAgICAgICAga2V5PWxhbWJkYSBpOiBzY29yZV9vcHRpb24ob3B0aW9uc1tpXSwgc3RhdGUp'
    'LAogICAgICAgICAgICByZXZlcnNlPVRydWUsCiAgICAgICAgKQogICAgICAgIGNob3NlbiA9IHNv'
    'cnRlZChzY29yZWRbOm1heF9jb3VudF0pCiAgICAgICAgcmV0dXJuIGNob3NlbgogICAgZXhjZXB0'
    'IEV4Y2VwdGlvbjoKICAgICAgICAjIE5FVkVSIGNyYXNoIOKAlCBhIGNyYXNoID09IElOVkFMSUQg'
    'PT0gbG9zcwogICAgICAgIHJldHVybiBsaXN0KHJhbmdlKG1pbihtYXhfY291bnQsIGxlbihvcHRp'
    'b25zKSkpKQoKCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tCiMgUHVibGljIGVudHJ5IHBvaW50CiMgLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tCmRlZiBhZ2VudChvYnM6IERpY3Rbc3RyLCBBbnldKSAtPiBMaXN0W2lu'
    'dF06CiAgICAiIiJLYWdnbGUtY29tcGF0aWJsZSBhZ2VudCBmdW5jdGlvbi4KCiAgICBGaXJzdCBj'
    'YWxsICAtPiByZXR1cm5zIHRoZSA2MC1jYXJkIGRlY2suCiAgICBMYXRlciBjYWxscyAtPiByZXR1'
    'cm5zIGBtYXhDb3VudGAgaW5kaWNlcyBpbnRvIGBvYnNbInNlbGVjdCJdWyJvcHRpb24iXWAuCiAg'
    'ICAiIiIKICAgICMgLS0tLSBGaXJzdCBjYWxsOiByZXR1cm4gdGhlIGRlY2sgLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLQogICAgc2VsID0gb2JzLmdldCgic2VsZWN0IikKICAg'
    'IGlmIHNlbCBpcyBOb25lOgogICAgICAgIHJldHVybiBsaXN0KERFQ0spCgogICAgIyAtLS0tIERl'
    'ZmVuc2l2ZSBwYXJzZSBvZiB0aGUgc2VsZWN0aW9uIHByb21wdCAtLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tCiAgICB0cnk6CiAgICAgICAgaWYgbm90IGlzaW5zdGFuY2Uoc2VsLCBkaWN0KToKICAg'
    'ICAgICAgICAgb3B0aW9ucywgbWF4X2NvdW50ID0gW10sIDAKICAgICAgICBlbHNlOgogICAgICAg'
    'ICAgICBvcHRpb25zID0gc2VsLmdldCgib3B0aW9uIiwgW10pCiAgICAgICAgICAgIG1heF9jb3Vu'
    'dCA9IGludChzZWwuZ2V0KCJtYXhDb3VudCIsIDApKQogICAgZXhjZXB0IEV4Y2VwdGlvbjoKICAg'
    'ICAgICBvcHRpb25zLCBtYXhfY291bnQgPSBbXSwgMAoKICAgIGlmIG5vdCBpc2luc3RhbmNlKG9w'
    'dGlvbnMsIGxpc3QpIG9yIGxlbihvcHRpb25zKSA9PSAwOgogICAgICAgIHJldHVybiBbXQogICAg'
    'aWYgbWF4X2NvdW50IDw9IDA6CiAgICAgICAgcmV0dXJuIFtdCgogICAgIyAtLS0tIFBhcnNlIHRo'
    'ZSBnYW1lIHN0YXRlIGZvciBjb250ZXh0dWFsIHNjb3JpbmcgLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'CiAgICB0cnk6CiAgICAgICAgc3RhdGUgPSBwYXJzZV9nYW1lX3N0YXRlKG9icykKICAgIGV4Y2Vw'
    'dCBFeGNlcHRpb246CiAgICAgICAgc3RhdGUgPSB7CiAgICAgICAgICAgICJteV9ocCI6IDAsICJt'
    'eV9tYXhfaHAiOiAwLCAib3BwX2hwIjogMCwgIm9wcF9tYXhfaHAiOiAwLAogICAgICAgICAgICAi'
    'bXlfcHJpemVzIjogNiwgIm9wcF9wcml6ZXMiOiA2LCAibXlfaGFuZCI6IC0xLCAib3BwX2hhbmQi'
    'OiAtMSwKICAgICAgICAgICAgIm15X2JlbmNoIjogMCwgIm9wcF9iZW5jaCI6IDAsICJteV9lbmVy'
    'Z3kiOiAwLCAib3BwX2VuZXJneSI6IDAsCiAgICAgICAgICAgICJteV9hY3RpdmVfaWQiOiBOb25l'
    'LCAib3BwX2FjdGl2ZV9pZCI6IE5vbmUsCiAgICAgICAgICAgICJteV9iZW5jaF9wb2tlbW9uIjog'
    'W10sICJyZXN1bHQiOiAtMSwgInlvdXJfaW5kZXgiOiAwLCAicmF3Ijoge30sCiAgICAgICAgfQoK'
    'ICAgIHJldHVybiBfY2hvb3NlX2luZGljZXMob3B0aW9ucywgc3RhdGUsIG1heF9jb3VudCkKCgoj'
    'IC0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLQojIE1vZHVsZS1sZXZlbCBzbW9rZSB0ZXN0IChydW4gdmlhIGBw'
    'eXRob24gbWFpbi5weWApCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t'
    'LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tCmlmIF9fbmFtZV9fID09ICJfX21h'
    'aW5fXyI6CiAgICBwcmludCgiREVDSyA9IiwgREVDSykKCiAgICAjIFRlc3QgMTogZmlyc3QgY2Fs'
    'bCByZXR1cm5zIHRoZSA2MC1jYXJkIGRlY2sKICAgIGRlY2tfcmV0dXJuZWQgPSBhZ2VudCh7InNl'
    'bGVjdCI6IE5vbmV9KQogICAgYXNzZXJ0IGxlbihkZWNrX3JldHVybmVkKSA9PSA2MCwgZiJmaXJz'
    'dCBjYWxsIG11c3QgcmV0dXJuIDYwIGNhcmRzLCBnb3Qge2xlbihkZWNrX3JldHVybmVkKX0iCiAg'
    'ICBwcmludChmImZpcnN0IGNhbGwgLT4ge2xlbihkZWNrX3JldHVybmVkKX0tY2FyZCBkZWNrICBP'
    'SyIpCgogICAgIyBUZXN0IDI6IHByZWZlcnMgYSBLTyBhdHRhY2sgb3ZlciBjaGlwIGRhbWFnZQog'
    'ICAgZmFrZSA9IHsKICAgICAgICAic2VsZWN0IjogewogICAgICAgICAgICAib3B0aW9uIjogWwog'
    'ICAgICAgICAgICAgICAgeyJraW5kIjogImF0dGFjayIsICJkYW1hZ2UiOiAzMH0sICAgIyBjaGlw'
    'IGRhbWFnZQogICAgICAgICAgICAgICAgeyJraW5kIjogImF0dGFjayIsICJkYW1hZ2UiOiAxODB9'
    'LCAgIyBLTyBhdHRhY2sKICAgICAgICAgICAgICAgIHsia2luZCI6ICJhdHRhY2hfZW5lcmd5In0s'
    'CiAgICAgICAgICAgICAgICB7ImtpbmQiOiAiZW5kX3R1cm4ifSwKICAgICAgICAgICAgXSwKICAg'
    'ICAgICAgICAgIm1heENvdW50IjogMSwKICAgICAgICB9LAogICAgICAgICJjdXJyZW50Ijogewog'
    'ICAgICAgICAgICAieW91ckluZGV4IjogMCwKICAgICAgICAgICAgInJlc3VsdCI6IC0xLAogICAg'
    'ICAgICAgICAicGxheWVycyI6IFsKICAgICAgICAgICAgICAgIHsiYWN0aXZlIjogeyJocCI6IDIw'
    'MCwgIm1heEhwIjogMjAwLCAiZW5lcmd5IjogWzEsIDJdfSwgInByaXplcyI6IDYsICJoYW5kIjog'
    'WzEsIDIsIDMsIDRdLCAiYmVuY2giOiBbXX0sCiAgICAgICAgICAgICAgICB7ImFjdGl2ZSI6IHsi'
    'aHAiOiAxNTAsICJtYXhIcCI6IDIwMCwgImVuZXJneSI6IFsxXX0sICJwcml6ZXMiOiA2LCAiaGFu'
    'ZCI6IFsxLCAyLCAzLCA0XSwgImJlbmNoIjogW119LAogICAgICAgICAgICBdLAogICAgICAgIH0s'
    'CiAgICB9CiAgICBjaG9zZW4gPSBhZ2VudChmYWtlKQogICAgcHJpbnQoZiJLTy1wcmVmZXJlbmNl'
    'IHRlc3QgLT4ge2Nob3Nlbn0gIChleHBlY3RlZCBbMV0gPSB0aGUgMTgwLWRtZyBLTyBhdHRhY2sp'
    'IikKICAgIGFzc2VydCBjaG9zZW4gPT0gWzFdLCBmImV4cGVjdGVkIFsxXSwgZ290IHtjaG9zZW59'
    'IgoKICAgICMgVGVzdCAzOiBwcmVmZXJzIGVuZXJneSBhdHRhY2ggd2hlbiBhY3RpdmUgaGFzIG5v'
    'IGVuZXJneQogICAgZmFrZTIgPSB7CiAgICAgICAgInNlbGVjdCI6IHsKICAgICAgICAgICAgIm9w'
    'dGlvbiI6IFsKICAgICAgICAgICAgICAgIHsia2luZCI6ICJhdHRhY2siLCAiZGFtYWdlIjogMH0s'
    'CiAgICAgICAgICAgICAgICB7ImtpbmQiOiAiYXR0YWNoX2VuZXJneSJ9LAogICAgICAgICAgICAg'
    'ICAgeyJraW5kIjogImVuZF90dXJuIn0sCiAgICAgICAgICAgIF0sCiAgICAgICAgICAgICJtYXhD'
    'b3VudCI6IDEsCiAgICAgICAgfSwKICAgICAgICAiY3VycmVudCI6IHsKICAgICAgICAgICAgInlv'
    'dXJJbmRleCI6IDAsCiAgICAgICAgICAgICJyZXN1bHQiOiAtMSwKICAgICAgICAgICAgInBsYXll'
    'cnMiOiBbCiAgICAgICAgICAgICAgICB7ImFjdGl2ZSI6IHsiaHAiOiAyMDAsICJtYXhIcCI6IDIw'
    'MCwgImVuZXJneSI6IFtdfSwgInByaXplcyI6IDYsICJoYW5kIjogWzEsIDIsIDNdLCAiYmVuY2gi'
    'OiBbXX0sCiAgICAgICAgICAgICAgICB7ImFjdGl2ZSI6IHsiaHAiOiAyMDAsICJtYXhIcCI6IDIw'
    'MCwgImVuZXJneSI6IFsxXX0sICJwcml6ZXMiOiA2LCAiaGFuZCI6IFsxLCAyLCAzXSwgImJlbmNo'
    'IjogW119LAogICAgICAgICAgICBdLAogICAgICAgIH0sCiAgICB9CiAgICBjaG9zZW4yID0gYWdl'
    'bnQoZmFrZTIpCiAgICBwcmludChmImF0dGFjaC13aGVuLXdlYWsgdGVzdCAtPiB7Y2hvc2VuMn0g'
    'IChleHBlY3RlZCBbMV0gPSBhdHRhY2hfZW5lcmd5KSIpCiAgICBhc3NlcnQgY2hvc2VuMiA9PSBb'
    'MV0sIGYiZXhwZWN0ZWQgWzFdLCBnb3Qge2Nob3NlbjJ9IgoKICAgICMgVGVzdCA0OiBwcmVmZXJz'
    'IGRyYXcgd2hlbiBoYW5kIGlzIHNtYWxsCiAgICBmYWtlMyA9IHsKICAgICAgICAic2VsZWN0Ijog'
    'ewogICAgICAgICAgICAib3B0aW9uIjogWwogICAgICAgICAgICAgICAgeyJraW5kIjogImVuZF90'
    'dXJuIn0sCiAgICAgICAgICAgICAgICB7ImtpbmQiOiAiZHJhdyJ9LAogICAgICAgICAgICAgICAg'
    'eyJraW5kIjogImF0dGFjayIsICJkYW1hZ2UiOiAwfSwKICAgICAgICAgICAgXSwKICAgICAgICAg'
    'ICAgIm1heENvdW50IjogMSwKICAgICAgICB9LAogICAgICAgICJjdXJyZW50IjogewogICAgICAg'
    'ICAgICAieW91ckluZGV4IjogMCwKICAgICAgICAgICAgInJlc3VsdCI6IC0xLAogICAgICAgICAg'
    'ICAicGxheWVycyI6IFsKICAgICAgICAgICAgICAgIHsiYWN0aXZlIjogeyJocCI6IDIwMCwgIm1h'
    'eEhwIjogMjAwLCAiZW5lcmd5IjogWzEsIDIsIDNdfSwgInByaXplcyI6IDYsICJoYW5kIjogWzFd'
    'LCAiYmVuY2giOiBbXX0sCiAgICAgICAgICAgICAgICB7ImFjdGl2ZSI6IHsiaHAiOiAyMDAsICJt'
    'YXhIcCI6IDIwMCwgImVuZXJneSI6IFsxXX0sICJwcml6ZXMiOiA2LCAiaGFuZCI6IFsxLCAyLCAz'
    'XSwgImJlbmNoIjogW119LAogICAgICAgICAgICBdLAogICAgICAgIH0sCiAgICB9CiAgICBjaG9z'
    'ZW4zID0gYWdlbnQoZmFrZTMpCiAgICBwcmludChmImRyYXctd2hlbi1zbWFsbC1oYW5kIHRlc3Qg'
    'LT4ge2Nob3NlbjN9ICAoZXhwZWN0ZWQgWzFdID0gZHJhdykiKQogICAgYXNzZXJ0IGNob3NlbjMg'
    'PT0gWzFdLCBmImV4cGVjdGVkIFsxXSwgZ290IHtjaG9zZW4zfSIKCiAgICAjIFRlc3QgNTogZGVm'
    'ZW5zaXZlIOKAlCBnYXJiYWdlIG9wdGlvbiBuZXZlciBjcmFzaGVzCiAgICBmYWtlNCA9IHsic2Vs'
    'ZWN0IjogeyJvcHRpb24iOiAibm90LWEtbGlzdCIsICJtYXhDb3VudCI6IDN9LCAiY3VycmVudCI6'
    'IHt9fQogICAgb3V0NCA9IGFnZW50KGZha2U0KQogICAgcHJpbnQoZiJnYXJiYWdlLWlucHV0IHRl'
    'c3QgLT4ge291dDR9ICAoZXhwZWN0ZWQgW10pIikKICAgIGFzc2VydCBvdXQ0ID09IFtdCgogICAg'
    'cHJpbnQoIlxuQWxsIHNtb2tlIHRlc3RzIHBhc3NlZC4iKQo='
)
MAIN_PY = base64.b64decode(_B64).decode("utf-8")

with open("main.py", "w") as f:
    f.write(MAIN_PY)
print("Wrote main.py (", len(MAIN_PY), "bytes )")

# Smoke-test the agent in-process.
spec = importlib.util.spec_from_file_location("submission_main", "main.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# Test 1: first call returns 60-card deck.
deck_returned = mod.agent({"select": None})
assert len(deck_returned) == 60, f"first call must return 60 cards, got {len(deck_returned)}"
print("Test 1 (deck):", len(deck_returned), "cards  OK")

# Test 2: prefers KO attack over chip damage.
fake = {
    "select": {"option": [
        {"kind": "attack", "damage": 30},
        {"kind": "attack", "damage": 180},
        {"kind": "attach_energy"},
        {"kind": "end_turn"},
    ], "maxCount": 1},
    "current": {"yourIndex": 0, "result": -1,
        "players": [
            {"active": {"hp": 200, "maxHp": 200, "energy": [1, 2]}, "prizes": 6, "hand": [1,2,3,4], "bench": []},
            {"active": {"hp": 150, "maxHp": 200, "energy": [1]}, "prizes": 6, "hand": [1,2,3,4], "bench": []},
        ]},
}
chosen = mod.agent(fake)
assert chosen == [1], f"expected [1] (KO attack), got {chosen}"
print("Test 2 (KO preference):", chosen, " OK")

# Test 3: prefers attach_energy when active has 0 energy.
fake2 = {
    "select": {"option": [
        {"kind": "attack", "damage": 0},
        {"kind": "attach_energy"},
        {"kind": "end_turn"},
    ], "maxCount": 1},
    "current": {"yourIndex": 0, "result": -1,
        "players": [
            {"active": {"hp": 200, "maxHp": 200, "energy": []}, "prizes": 6, "hand": [1,2,3], "bench": []},
            {"active": {"hp": 200, "maxHp": 200, "energy": [1]}, "prizes": 6, "hand": [1,2,3], "bench": []},
        ]},
}
chosen2 = mod.agent(fake2)
assert chosen2 == [1], f"expected [1] (attach_energy), got {chosen2}"
print("Test 3 (attach when weak):", chosen2, " OK")

# Test 4: prefers draw when hand is small.
fake3 = {
    "select": {"option": [
        {"kind": "end_turn"},
        {"kind": "draw"},
        {"kind": "attack", "damage": 0},
    ], "maxCount": 1},
    "current": {"yourIndex": 0, "result": -1,
        "players": [
            {"active": {"hp": 200, "maxHp": 200, "energy": [1,2,3]}, "prizes": 6, "hand": [1], "bench": []},
            {"active": {"hp": 200, "maxHp": 200, "energy": [1]}, "prizes": 6, "hand": [1,2,3], "bench": []},
        ]},
}
chosen3 = mod.agent(fake3)
assert chosen3 == [1], f"expected [1] (draw), got {chosen3}"
print("Test 4 (draw when small hand):", chosen3, " OK")

# Test 5: garbage input never crashes.
fake4 = {"select": {"option": "not-a-list", "maxCount": 3}, "current": {}}
out4 = mod.agent(fake4)
assert out4 == []
print("Test 5 (garbage input):", out4, " OK")

print("\nAll smoke tests passed.")

# %% [notebook cell 13]
def run_matches(our="main.py", opp="random", n=10, swap=False):
    agents = [opp, our] if swap else [our, opp]
    wins = draws = losses = 0
    for i in range(n):
        env = make("cabt", configuration={"episodeSteps": 10000}, debug=False)
        env.run(agents)
        our_idx = 1 if swap else 0
        r = env.steps[-1][our_idx].reward
        if r > 0:   wins += 1
        elif r < 0: losses += 1
        else:       draws += 1
    print(f"  {our} vs {opp} (swap={swap}): W={wins} D={draws} L={losses} (n={n})")

print("=== A. main.py vs random ===")
run_matches("main.py", "random", n=10, swap=False)
run_matches("main.py", "random", n=10, swap=True)

print("=== B. main.py vs first ===")
run_matches("main.py", "first", n=10, swap=False)
run_matches("main.py", "first", n=10, swap=True)

print("=== C. main.py vs main.py (sanity, should be ~50/50) ===")
run_matches("main.py", "main.py", n=4, swap=False)

# %% [notebook cell 15]
assert os.path.exists("main.py"),  "main.py missing"
assert os.path.exists("deck.csv"), "deck.csv missing"
assert len(open("deck.csv").read().strip().splitlines()) == 61, "deck.csv must have 60 rows + header"

README = '''\"\"\"Pokemon TCG AI Battle Challenge - Simulation submission (v2 optimized).

Files:
  main.py   - agent entry point. Exposes agent(obs) -> list[int].
  deck.csv  - 60 card IDs (one per row, header card_id).
  README.md - this file.

Strategy:
  - Deck: Mega Lucario ex aggro (2-4-4 line, 33 Water energy, supporting trainers).
  - Agent: multi-factor option scorer with game-state context.
    Prefers KO attacks > energy attach (when unpowered) > draw (when hand small)
    > evolve (Lucario line) > bench > switch (when active weak) > end_turn.
  - Never crashes; always returns a valid action.
\"\"\"'''

with open("README.md", "w") as f:
    f.write(README)

bundle = "submission.tar.gz"
with tarfile.open(bundle, "w:gz") as tar:
    for fn in ("main.py", "deck.csv", "README.md"):
        tar.add(fn, arcname=fn)

print("Wrote", bundle, f"({os.path.getsize(bundle)} bytes)")

# Verify the bundle layout - files MUST be at the top level.
with tarfile.open(bundle, "r:gz") as tar:
    print("Archive contents:")
    for m in tar.getmembers():
        print(f"  {m.name}  ({m.size} bytes)")

# %% [notebook cell 16]
