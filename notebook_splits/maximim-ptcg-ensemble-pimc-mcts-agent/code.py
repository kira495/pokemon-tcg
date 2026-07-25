# Extracted from maximim__ptcg-ensemble-pimc-mcts-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
DECK = [
    1158, 721, 721, 722, 722, 722, 722, 723, 723, 723,
    723, 1145, 1145, 1145, 1145, 1205, 1205, 1227, 1227, 1227,
    1227, 1235, 1235, 1235, 1235, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
]
assert len(DECK) == 60
open("deck.csv", "w").write("\n".join(str(c) for c in DECK) + "\n")
print("deck.csv:", len(DECK), "cards")

# %% [notebook cell 5]
# [IPython cell magic] %%writefile heuristic.py
"""Generic heuristic agent for the Pokémon TCG AI Battle Challenge.

Design goals
------------
* **Deck-agnostic.** It reads the engine card database (`all_card_data`,
  `all_attack`) instead of hard-coding card IDs, so it plays *any* legal
  60-card deck reasonably. This makes it a clean, reusable baseline.
* **Never throws.** Every decision is wrapped; on any unexpected input it
  falls back to a guaranteed-legal selection. A raised exception is an engine
  error and effectively a loss, so robustness beats cleverness.
* **Never stalls.** A per-turn action cap forces the turn to end well before
  the 10-minute match clock could be exhausted by a logic loop.

The agent contract (from the official sample): `agent(obs_dict) -> list[int]`.
Returned values are indices into `obs.select.option`; the list length must be
in `[minCount, maxCount]` with no duplicates. At the very first call
`obs.select is None` and we must return the 60 card IDs of our deck.
"""
from __future__ import annotations

import os
import random

from cg.api import (
    AreaType,
    Card,
    CardType,
    EnergyType,
    Observation,
    OptionType,
    Pokemon,
    SelectContext,
    all_attack,
    all_card_data,
    to_observation_class,
)

# --------------------------------------------------------------------------- #
# Static data: load once.
# --------------------------------------------------------------------------- #
_CARD_TABLE = {c.cardId: c for c in all_card_data()}
_ATTACK_TABLE = {a.attackId: a for a in all_attack()}

def _load_deck() -> list[int]:
    """Load the 60-card deck. Never raises at import: a broken/missing file
    must not prevent the agent module from loading."""
    candidates = ["deck.csv", "/kaggle_simulations/agent/deck.csv"]
    # The Kaggle agent runner exec()s this file with no __file__ defined, so
    # reference it defensively (only useful for local runs anyway).
    try:
        candidates.append(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck.csv")
        )
    except NameError:
        pass
    for path in candidates:
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    ids = [int(line) for line in f.read().splitlines() if line.strip()]
                if ids:
                    return ids
        except (OSError, ValueError):
            continue
    return []


MY_DECK = _load_deck()

# Safety valve: end the turn once we have taken this many actions, so a logic
# loop can never burn the match clock.
_MAX_TURN_ACTIONS = 40


# --------------------------------------------------------------------------- #
# Small helpers.
# --------------------------------------------------------------------------- #
def _clamp_k(select) -> int:
    """How many options to return for this selection."""
    n = len(select.option)
    return max(0, min(select.maxCount, n))


def _legal_fallback(select) -> list[int]:
    """A guaranteed-legal selection.

    Legal length must satisfy `minCount <= len <= maxCount` and `len <= n`.
    When `maxCount <= 0` the only legal length is 0 (a `minCount>0, maxCount==0`
    select is self-contradictory and has no legal answer — we return [] as the
    least-harmful best effort). Otherwise we return at least `minCount` (or 1)
    indices, capped by `maxCount` and `n`."""
    n = len(select.option)
    hi = select.maxCount
    if n == 0 or hi <= 0:
        return []
    lo = max(select.minCount, 0)
    k = min(max(lo, 1), hi, n)
    return list(range(k))


def _get_card(obs: Observation, area, index, player_index):
    """Resolve an option's (area, index, player) to the actual Card/Pokemon."""
    try:
        player = obs.current.players[player_index]
        if area == AreaType.DECK:
            return obs.select.deck[index]
        if area == AreaType.HAND:
            return player.hand[index]
        if area == AreaType.DISCARD:
            return player.discard[index]
        if area == AreaType.ACTIVE:
            return player.active[index]
        if area == AreaType.BENCH:
            return player.bench[index]
        if area == AreaType.PRIZE:
            return player.prize[index]
        if area == AreaType.STADIUM:
            return obs.current.stadium[index]
        if area == AreaType.LOOKING and obs.current.looking:
            return obs.current.looking[index]
    except (IndexError, TypeError, AttributeError):
        return None
    return None


def _is_pokemon(card) -> bool:
    data = _CARD_TABLE.get(getattr(card, "id", None))
    return data is not None and data.cardType == CardType.POKEMON


def _pokemon_value(p: Pokemon) -> float:
    """Rough standalone value of a Pokémon already in play (higher = keep it)."""
    data = _CARD_TABLE.get(p.id)
    if data is None:
        return 0.0
    score = p.hp + 30 * len(p.energies) + 20 * len(p.tools)
    if data.attacks:
        score += 40
    if data.stage2:
        score += 60
    elif data.stage1:
        score += 30
    return score


def _best_attack_damage(attacker: Pokemon) -> int:
    """Highest printed damage among the attacker's known attacks (0 if none)."""
    data = _CARD_TABLE.get(attacker.id)
    if data is None:
        return 0
    best = 0
    for aid in data.attacks:
        atk = _ATTACK_TABLE.get(aid)
        if atk and atk.damage > best:
            best = atk.damage
    return best


def _effective_damage(attacker: Pokemon, attack_id: int, defender: Pokemon) -> int:
    """Printed damage adjusted for the defender's weakness/resistance."""
    atk = _ATTACK_TABLE.get(attack_id)
    if atk is None:
        return 0
    dmg = atk.damage
    atk_data = _CARD_TABLE.get(attacker.id)
    def_data = _CARD_TABLE.get(defender.id)
    if atk_data and def_data and dmg > 0:
        atype = atk_data.energyType
        if def_data.weakness is not None and def_data.weakness == atype:
            dmg *= 2
        elif def_data.resistance is not None and def_data.resistance == atype:
            dmg = max(0, dmg - 30)
    return dmg


# --------------------------------------------------------------------------- #
# Main-phase action scoring. Each agent() call applies ONE main action; the
# engine re-asks until we choose END (or attack, which ends the turn). Scores
# are tuned so that board-building and energy attachment happen first, then the
# attack, with END as the lowest positive fallback.
# --------------------------------------------------------------------------- #
def _score_main_option(obs: Observation, option) -> float:
    state = obs.current
    me = state.players[state.yourIndex]
    opp = state.players[1 - state.yourIndex]
    t = option.type

    if t == OptionType.EVOLVE:
        return 9000.0  # evolving is almost always strictly good

    if t == OptionType.PLAY:
        card = _get_card(obs, AreaType.HAND, option.index, state.yourIndex)
        data = _CARD_TABLE.get(getattr(card, "id", None))
        if data is None:
            return 100.0
        if data.cardType == CardType.POKEMON:
            # Develop the board, but do not over-extend the bench.
            bench_used = len([p for p in me.bench if p is not None])
            if bench_used >= me.benchMax:
                return -1.0
            return 8000.0
        # Trainer / item / supporter: drawing and searching is good on average.
        if data.cardType == CardType.SUPPORTER:
            return 5000.0 if not state.supporterPlayed else -1.0
        if data.cardType == CardType.STADIUM:
            return 1500.0 if not state.stadiumPlayed else -1.0
        return 4000.0  # item

    if t == OptionType.ABILITY:
        return 7000.0  # use offered (legal) abilities; engine limits repeats

    if t == OptionType.ATTACH:
        # Manual energy / tool attachment. Prefer fuelling the active attacker,
        # else the strongest bench Pokémon.
        target = _get_card(obs, option.inPlayArea, option.inPlayIndex, state.yourIndex)
        score = 6000.0
        if option.inPlayArea == AreaType.ACTIVE:
            score += 500.0
        if isinstance(target, Pokemon):
            score += _best_attack_damage(target) - 10 * len(target.energies)
        return score

    if t == OptionType.ATTACK:
        # Attack ends the turn: keep it below setup actions but above END.
        active = me.active[0] if me.active and me.active[0] else None
        defender = opp.active[0] if opp.active and opp.active[0] else None
        if active is None or defender is None:
            return 1500.0
        dmg = _effective_damage(active, option.attackId, defender)
        score = 1000.0 + dmg
        if dmg >= defender.hp:  # knockout
            score += 5000.0
        return score

    if t == OptionType.RETREAT:
        # Only worth it if the active cannot meaningfully attack and a better
        # attacker waits on the bench. Kept just above END, gated on not having
        # already retreated, to avoid attach/retreat loops.
        if state.retreated:
            return -1.0
        active = me.active[0] if me.active and me.active[0] else None
        if active is None:
            return -1.0
        active_dmg = _best_attack_damage(active)
        bench_best = max((_best_attack_damage(p) for p in me.bench if p is not None), default=0)
        return 600.0 if bench_best > active_dmg and active_dmg == 0 else -1.0

    if t == OptionType.END:
        return 0.5  # lowest positive: chosen only when nothing productive remains

    return 50.0


# --------------------------------------------------------------------------- #
# Non-main selection contexts.
# --------------------------------------------------------------------------- #
def _score_choose_pokemon(obs, option) -> float:
    """For SWITCH / TO_ACTIVE / setup: prefer a healthy, ready attacker."""
    card = _get_card(obs, option.area, option.index, option.playerIndex)
    if not isinstance(card, Pokemon):
        # At setup the choices are hand cards (Card, not Pokemon yet).
        if isinstance(card, Card):
            data = _CARD_TABLE.get(card.id)
            if data is None:
                return 0.0
            return data.hp + (40 if data.attacks else 0)
        return 0.0
    return _pokemon_value(card) + _best_attack_damage(card)


def _score_acquire_card(obs, option) -> float:
    """For TO_HAND / search: value of taking this card (prefer Pokémon & energy,
    avoid piling duplicates)."""
    card = _get_card(obs, option.area, option.index, option.playerIndex)
    data = _CARD_TABLE.get(getattr(card, "id", None))
    if data is None:
        return 0.0
    state = obs.current
    me = state.players[state.yourIndex]
    on_field = len([p for p in (me.active + me.bench) if p is not None])
    in_hand_same = sum(1 for c in (me.hand or []) if c.id == card.id)
    score = 100.0 - 40.0 * in_hand_same
    if data.cardType == CardType.POKEMON:
        score += 80.0 if (data.basic and on_field < 3) else 40.0
    elif data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
        score += 60.0
    else:
        score += 30.0
    return score


def _score_discard_card(obs, option) -> float:
    """For DISCARD: lower score = discard first (shed energy/duplicates, keep
    Pokémon and trainers)."""
    card = _get_card(obs, option.area, option.index, option.playerIndex)
    data = _CARD_TABLE.get(getattr(card, "id", None))
    if data is None:
        return 0.0
    if data.cardType == CardType.BASIC_ENERGY:
        return 1.0
    if data.cardType == CardType.SPECIAL_ENERGY:
        return 2.0
    if data.cardType == CardType.POKEMON:
        return 9.0
    return 5.0


def _yes_no_indices(obs, select) -> list[int]:
    """Resolve YES/NO style prompts by context, returning the matching index."""
    ctx = select.context
    # Default policy per context (True == choose YES).
    say_yes = True
    if ctx == SelectContext.IS_FIRST:
        say_yes = True            # take the first turn
    elif ctx == SelectContext.MULLIGAN:
        say_yes = False           # keep the opening hand; don't gift cards
    elif ctx == SelectContext.COIN_HEAD:
        say_yes = True
    # ACTIVATE / FIRST_EFFECT / AFFECT_* default to YES (use offered effects).
    want = OptionType.YES if say_yes else OptionType.NO
    for i, o in enumerate(select.option):
        if o.type == want:
            return [i]
    return _legal_fallback(select)


def _number_indices(obs, select) -> list[int]:
    """NUMBER prompts (draw count, damage counters, …): take the largest."""
    best_i, best_n = None, None
    for i, o in enumerate(select.option):
        n = o.number if o.number is not None else 0
        if best_n is None or n > best_n:
            best_i, best_n = i, n
    return [best_i] if best_i is not None else _legal_fallback(select)


def _topk_by(scores: list[float], k: int) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return order[:k]


def _bottomk_by(scores: list[float], k: int) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    return order[:k]


# --------------------------------------------------------------------------- #
# Dispatch.
# --------------------------------------------------------------------------- #
def _decide(obs: Observation) -> list[int]:
    select = obs.select
    if select is None:
        return MY_DECK

    k = _clamp_k(select)
    if k == 0:
        return _legal_fallback(select)

    ctx = select.context
    opts = select.option

    # Forced YES/NO.
    types = {o.type for o in opts}
    if types <= {OptionType.YES, OptionType.NO} and types:
        return _yes_no_indices(obs, select)

    # NUMBER selections.
    if all(o.type == OptionType.NUMBER for o in opts):
        return _number_indices(obs, select)

    # MAIN phase: one best action, with a per-turn safety cap.
    if ctx == SelectContext.MAIN:
        if obs.current.turnActionCount >= _MAX_TURN_ACTIONS:
            # Force progress: attack if possible, otherwise end the turn.
            for i, o in enumerate(opts):
                if o.type == OptionType.ATTACK:
                    return [i]
            for i, o in enumerate(opts):
                if o.type == OptionType.END:
                    return [i]
        scores = [_score_main_option(obs, o) for o in opts]
        return _topk_by(scores, 1)

    # Discard-type contexts: shed the least valuable, exactly minCount..k.
    if ctx in (
        SelectContext.DISCARD,
        SelectContext.DISCARD_ENERGY,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.TO_DECK,
        SelectContext.TO_DECK_BOTTOM,
    ):
        # Shed only what is required: discard exactly minCount (0 if optional).
        n_pick = min(max(select.minCount, 0), k)
        scores = [_score_discard_card(obs, o) for o in opts]
        return _bottomk_by(scores, n_pick)

    # Choosing an active / switch target / setup placement.
    if ctx in (
        SelectContext.SWITCH,
        SelectContext.TO_ACTIVE,
        SelectContext.SETUP_ACTIVE_POKEMON,
        SelectContext.SETUP_BENCH_POKEMON,
        SelectContext.TO_BENCH,
        SelectContext.TO_FIELD,
    ):
        scores = [_score_choose_pokemon(obs, o) for o in opts]
        # Setup bench: place as many basics as allowed (take top-k); otherwise
        # pick the single best.
        want = k if ctx == SelectContext.SETUP_BENCH_POKEMON else max(select.minCount, 1)
        want = min(want, k)
        return _topk_by(scores, want)

    # Acquiring cards to hand (search / draw-to-hand): take the best.
    if ctx in (SelectContext.TO_HAND, SelectContext.LOOK, SelectContext.TO_PRIZE):
        n_pick = min(max(select.minCount, 1), k)
        if ctx == SelectContext.TO_HAND:
            n_pick = k  # grab everything beneficial on offer
        scores = [_score_acquire_card(obs, o) for o in opts]
        return _topk_by(scores, n_pick)

    # Generic energy/card selections used by effects (attach targets, damage
    # placement, healing, etc.): pick by generic Pokémon value when possible.
    scores = []
    for o in opts:
        if o.type == OptionType.ENERGY:
            scores.append(1.0)  # any energy is interchangeable for a baseline
        else:
            card = _get_card(obs, o.area, o.index, o.playerIndex)
            scores.append(_pokemon_value(card) if isinstance(card, Pokemon) else 0.5)
    n_pick = min(max(select.minCount, 1), k)
    return _topk_by(scores, n_pick)


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    try:
        choice = _decide(obs)
        # Final safety: enforce legality (range, count, uniqueness).
        if obs.select is None:
            return choice
        n = len(obs.select.option)
        choice = [i for i in dict.fromkeys(choice) if 0 <= i < n]
        if len(choice) < obs.select.minCount or len(choice) > obs.select.maxCount:
            return _legal_fallback(obs.select)
        return choice
    except Exception:
        if obs.select is None:
            return MY_DECK
        return _legal_fallback(obs.select)

# %% [notebook cell 7]
# [IPython cell magic] %%writefile main.py
"""F1 agent: Ensemble-determinized MCTS over the official forward model.

Strategy (see PLAN.md):
  * On high-impact MAIN decisions, run an ensemble of determinized MCTS searches
    using the engine forward model (`search_begin`/`search_step`): each
    determinization samples the hidden state (our deck/prize split, a mirror
    prior for the opponent), runs UCT with a heuristic leaf evaluator, and the
    root action is chosen by aggregated visit counts across determinizations.
  * For everything else (setup, forced sub-selections, trivial choices) and on
    ANY search failure or low time, fall back to the F0 heuristic agent.

Robustness: the agent never throws (search is fully wrapped; fallback is the
audited F0 agent), and the search is bounded by both a simulation cap and a
wall-clock deadline so it can never exhaust the match clock.
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
from collections import Counter

# Make the sibling heuristic module importable under the Kaggle runner, which
# exec()s main.py with the agent dir on sys.path (same as the cg import).
for _p in ("/kaggle_simulations/agent", os.getcwd()):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import heuristic  # the frozen F0 agent (fallback + helpers + MY_DECK)

from cg.api import (
    CardType,
    SelectContext,
    to_observation_class,
    search_begin,
    search_step,
    search_end,
)

CARD_TABLE = heuristic._CARD_TABLE
MY_DECK = heuristic.MY_DECK

# ----- Tunable search parameters (the harness may override these) ----------- #
# Config validated on R34: F1 beats F0 ~60% over 256 games, 0 errors/timeouts.
N_DETERMINIZATIONS = 10     # independent determinized trees per decision
SIMS_PER_DET = 80           # MCTS simulations per determinization (cap)
TIME_BUDGET_S = 1.5         # wall-clock budget per searched decision
C_PUCT = 1.5                # exploration constant
MIN_OPTIONS_TO_SEARCH = 3   # only search MAIN decisions with >= this many options
ACTION_ENUM_CAP = 64        # max child actions enumerated per node
USE_ROLLOUT = True          # F0-guided rollout at leaves (vs static leaf eval)
ROLLOUT_DEPTH = 24          # max plies per rollout before static cutoff
OVERAGE_FLOOR_S = 90        # if Kaggle's banked time drops below this, stop searching

# Lightweight telemetry the harness reads (harmless on Kaggle).
STATS = {"searches": 0, "fallbacks": 0, "search_errors": 0, "decision_times": []}

# A basic Pokémon ID from our deck, used to seed opponent placeholders.
_BASIC_POKEMON_ID = next(
    (cid for cid in MY_DECK
     if CARD_TABLE.get(cid) and CARD_TABLE[cid].cardType == CardType.POKEMON
     and CARD_TABLE[cid].basic),
    MY_DECK[0] if MY_DECK else 1,
)


# --------------------------------------------------------------------------- #
# Determinization: sample a full hidden state consistent with public info.
# --------------------------------------------------------------------------- #
def _determinize(obs, your_index):
    state = obs.current
    me = state.players[your_index]
    opp = state.players[1 - your_index]

    # Our hidden cards (deck + prizes) = our decklist minus everything we can see
    # of ours (hand is visible to us, plus board attachments and discard).
    seen = Counter()
    for c in (me.hand or []):
        seen[c.id] += 1
    for p in (me.active + me.bench):
        if p is None:
            continue
        seen[p.id] += 1
        for grp in (p.energyCards, p.tools, p.preEvolution):
            for c in grp:
                seen[c.id] += 1
    for c in me.discard:
        seen[c.id] += 1

    remaining = []
    for cid, n in Counter(MY_DECK).items():
        remaining.extend([cid] * max(0, n - seen.get(cid, 0)))

    need = me.deckCount + len(me.prize)
    if len(remaining) < need:
        remaining += random.choices(MY_DECK, k=need - len(remaining))
    random.shuffle(remaining)
    your_deck = remaining[:me.deckCount]
    your_prize = remaining[me.deckCount:me.deckCount + len(me.prize)]

    # Opponent: unknown decklist -> mirror prior (sample from our pool). This is
    # a placeholder belief; F3 replaces it with an archetype model.
    def _mirror(n):
        return random.choices(MY_DECK, k=n) if n > 0 and MY_DECK else []

    opp_deck = _mirror(opp.deckCount)
    if opp_deck:
        opp_deck[0] = _BASIC_POKEMON_ID  # guarantee a basic in the opponent deck
    opp_prize = _mirror(len(opp.prize))
    opp_hand = _mirror(opp.handCount)
    opp_active = []
    if len(opp.active) > 0 and opp.active[0] is None:
        opp_active = [_BASIC_POKEMON_ID]

    return dict(
        your_deck=your_deck,
        your_prize=your_prize,
        opponent_deck=opp_deck,
        opponent_prize=opp_prize,
        opponent_hand=opp_hand,
        opponent_active=opp_active,
    )


# --------------------------------------------------------------------------- #
# Heuristic leaf evaluation (our perspective, in [-1, 1]). Fixed weights for
# now; F1.5 tunes them offline.
# --------------------------------------------------------------------------- #
def _state_value(obs, your_index) -> float:
    state = obs.current
    me = state.players[your_index]
    opp = state.players[1 - your_index]

    # Prize race dominates: we win as our prizes reach 0.
    prize = (len(opp.prize) - len(me.prize)) / 6.0

    def board(player):
        s = 0.0
        for p in (player.active + player.bench):
            if p is not None:
                s += p.hp + 25 * len(p.energies)
        return s

    board_term = (board(me) - board(opp)) / 1500.0
    return max(-0.99, min(0.99, 0.8 * prize + 0.2 * board_term))


# --------------------------------------------------------------------------- #
# MCTS over SearchStates.
# --------------------------------------------------------------------------- #
def _enumerate_actions(select):
    n = len(select.option)
    k = min(select.maxCount, n)
    actions = []
    indices = list(range(k))
    for _ in range(ACTION_ENUM_CAP):
        if any(i >= n for i in indices):
            break
        actions.append(indices.copy())
        for i in range(len(indices)):
            idx = len(indices) - i - 1
            if indices[idx] < n - i - 1:
                indices[idx] += 1
                for j in range(idx + 1, len(indices)):
                    indices[j] = indices[j - 1] + 1
                break
        else:
            break
    return actions


class _Node:
    __slots__ = ("state", "parent", "children", "visits", "total", "value", "terminal")

    def __init__(self, state, parent, your_index):
        self.state = state
        self.parent = parent
        self.visits = 0
        self.total = 0.0
        self.children = []  # list of [select(list[int]), child_node|None]
        obs = state.observation
        if obs.current is not None and obs.current.result >= 0:
            self.terminal = True
            r = obs.current.result
            self.value = 0.0 if r == 2 else (1.0 if r == your_index else -1.0)
        else:
            self.terminal = False
            self.value = _state_value(obs, your_index)
            for sel in _enumerate_actions(obs.select):
                self.children.append([sel, None])

    def backprop(self, value):
        node = self
        while node is not None:
            node.total += value
            node.visits += 1
            node = node.parent


def _rollout(state, your_index):
    """Play the determinized game forward from `state` using the F0 heuristic as
    the policy for BOTH players, then return the terminal/cutoff value in
    [-1, 1] from our perspective."""
    for _ in range(ROLLOUT_DEPTH):
        obs = state.observation
        cur = obs.current
        if cur is None:
            return 0.0
        if cur.result >= 0:
            return 0.0 if cur.result == 2 else (1.0 if cur.result == your_index else -1.0)
        try:
            sel = heuristic._decide(obs)
            n = len(obs.select.option)
            sel = [i for i in dict.fromkeys(sel) if 0 <= i < n]
            if not (obs.select.minCount <= len(sel) <= obs.select.maxCount):
                sel = heuristic._legal_fallback(obs.select)
            state = search_step(state.searchId, sel)
        except Exception:
            return _state_value(obs, your_index)
    return _state_value(state.observation, your_index)


def _run_determinization(obs, your_index, det, deadline):
    """Run one determinized MCTS; return {action_tuple: visit_count} for the root."""
    try:
        root_state = search_begin(obs, **det)
    except Exception:
        STATS["search_errors"] += 1
        return {}
    if root_state is None:
        search_end()
        return {}

    try:
        root = _Node(root_state, None, your_index)
        root.backprop(root.value)

        for _ in range(SIMS_PER_DET):
            if time.perf_counter() >= deadline:
                break
            node = root
            while True:
                if node.terminal or not node.children:
                    node.backprop(node.value)
                    break
                mover = node.state.observation.current.yourIndex
                best, best_score = None, -1e18
                cpuct = C_PUCT * math.sqrt(node.visits + 1)
                prior = 1.0 / len(node.children)
                for child in node.children:
                    cn = child[1]
                    if cn is None:
                        q = node.total / max(1, node.visits)  # first-play urgency
                        vis = 0
                    else:
                        q = cn.total / max(1, cn.visits)
                        vis = cn.visits
                    if mover != your_index:
                        q = -q
                    score = q + cpuct * prior / (1 + vis)
                    if score > best_score:
                        best_score, best = score, child
                if best[1] is None:
                    try:
                        ns = search_step(node.state.searchId, best[0])
                    except Exception:
                        STATS["search_errors"] += 1
                        node.backprop(node.value)
                        break
                    child_node = _Node(ns, node, your_index)
                    best[1] = child_node
                    if USE_ROLLOUT and not child_node.terminal:
                        leaf_v = _rollout(ns, your_index)
                    else:
                        leaf_v = child_node.value
                    child_node.backprop(leaf_v)
                    break
                node = best[1]
                if node.terminal:
                    node.backprop(node.value)
                    break

        return {tuple(sel): (cn.visits if cn else 0) for sel, cn in root.children}
    finally:
        search_end()


def _ensemble_search(obs, your_index):
    deadline = time.perf_counter() + TIME_BUDGET_S
    votes = {}
    for _ in range(N_DETERMINIZATIONS):
        if time.perf_counter() >= deadline:
            break
        det = _determinize(obs, your_index)
        for action, v in _run_determinization(obs, your_index, det, deadline).items():
            votes[action] = votes.get(action, 0) + v
    if not votes or not any(votes.values()):
        return None
    return list(max(votes, key=lambda a: votes[a]))


# --------------------------------------------------------------------------- #
# Dispatch.
# --------------------------------------------------------------------------- #
def _should_search(obs) -> bool:
    sel = obs.select
    if sel is None or obs.current is None or obs.search_begin_input is None:
        return False
    if sel.context != SelectContext.MAIN or sel.maxCount != 1:
        return False
    return len(sel.option) >= MIN_OPTIONS_TO_SEARCH


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return MY_DECK
    # Runner-aware safety: never burn the match's banked time below the floor.
    # `remainingOverageTime` is injected by the Kaggle episode runner (absent
    # locally, so this is a no-op in self-play).
    over = obs_dict.get("remainingOverageTime")
    time_ok = over is None or over > OVERAGE_FLOOR_S
    try:
        if time_ok and _should_search(obs):
            t0 = time.perf_counter()
            sel = _ensemble_search(obs, obs.current.yourIndex)
            STATS["decision_times"].append(time.perf_counter() - t0)
            STATS["searches"] += 1
            if sel is not None:
                n = len(obs.select.option)
                clean = [i for i in dict.fromkeys(sel) if 0 <= i < n]
                if obs.select.minCount <= len(clean) <= obs.select.maxCount:
                    return clean
        STATS["fallbacks"] += 1
    except Exception:
        STATS["fallbacks"] += 1
    return heuristic.agent(obs_dict)

# %% [notebook cell 9]
import glob, os, shutil, tarfile
from pathlib import Path
def find_cg_dir():
    for pat in ["/kaggle/input/**/sample_submission/cg", "/kaggle/input/**/cg-lib/cg", "/kaggle/input/**/cg"]:
        for p in glob.glob(pat, recursive=True):
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "api.py")):
                return p
    raise FileNotFoundError("cg SDK not found - attach the competition data.")
cg_path = find_cg_dir()
if os.path.exists("cg"): shutil.rmtree("cg")
shutil.copytree(cg_path, "cg")
def add_clean(tar, src, arc):
    for it in sorted(Path(src).rglob("*")):
        rel = it.relative_to(src)
        if it.is_file() and "__pycache__" not in rel.parts and it.suffix not in {".pyc", ".pyo"}:
            tar.add(it, arcname=str(Path(arc) / rel))
with tarfile.open("submission.tar.gz", "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add("heuristic.py", arcname="heuristic.py")
    tar.add("deck.csv", arcname="deck.csv")
    add_clean(tar, "cg", "cg")
with tarfile.open("submission.tar.gz") as tar: names = set(tar.getnames())
assert not ({"main.py","heuristic.py","deck.csv","cg/api.py","cg/libcg.so"} - names)
print("submission.tar.gz OK:", len(names), "entries (cg from", cg_path + ")")

# %% [notebook cell 11]
import importlib.util, random, sys, time
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("agent_mod", "main.py")
am = importlib.util.module_from_spec(spec); spec.loader.exec_module(am)
am.TIME_BUDGET_S = 0.5  # keep the notebook quick
from cg.api import to_observation_class
from cg.game import battle_start, battle_select, battle_finish
DECK_INT = [int(x) for x in DECK]
def random_agent(od):
    o = to_observation_class(od)
    if o.select is None: return DECK_INT
    n = len(o.select.option); k = min(o.select.maxCount, n)
    return random.sample(range(n), k) if k > 0 else []
def play(a0, a1, ms=3000):
    obs = None
    try:
        obs, sd = battle_start(DECK_INT, DECK_INT)
        if obs is None: return None, "start_fail"
        for _ in range(ms + 1):
            oc = to_observation_class(obs)
            if oc.current.result >= 0: return oc.current.result, ""
            obs = battle_select((a0 if oc.current.yourIndex == 0 else a1)(obs))
        return None, "timeout"
    except Exception as e: return None, f"{type(e).__name__}"
    finally:
        if obs is not None: battle_finish()
w = l = e = 0
for g in range(16):
    seat = g % 2
    r, err = play(am.agent, random_agent) if seat == 0 else play(random_agent, am.agent)
    if err: e += 1
    elif r == seat: w += 1
    elif r != 2: l += 1
print(f"sanity vs random: {w}W-{l}L errors={e} (16 games)")
