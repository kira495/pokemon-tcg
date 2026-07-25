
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