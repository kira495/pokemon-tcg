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
