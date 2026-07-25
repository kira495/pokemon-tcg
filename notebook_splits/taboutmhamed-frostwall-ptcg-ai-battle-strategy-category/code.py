# Extracted from taboutmhamed__frostwall-ptcg-ai-battle-strategy-category.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import os, sys, glob, json, time, random, math
from collections import Counter

# Locate the competition's cg package wherever Kaggle mounts it.
hits = glob.glob("/kaggle/input/**/cg/api.py", recursive=True)
assert hits, "cg/api.py not found under /kaggle/input -- attach the competition data."
CG_DIR = os.path.dirname(os.path.dirname(hits[0]))
if CG_DIR not in sys.path:
    sys.path.insert(0, CG_DIR)
print("cg dir:", CG_DIR)

from cg.api import all_card_data, all_attack, to_observation_class
from cg.game import battle_start, battle_select, battle_finish
CARDS = {c.cardId: c for c in all_card_data()}
ATTACKS = {a.attackId: a for a in all_attack()}
print("Engine loaded. Cards:", len(CARDS), "| Attacks:", len(ATTACKS))

# Locate the EN card metadata CSV (for human-readable names / pool stats).
import csv as _csv
CSV_ROWS = []
for p in glob.glob("/kaggle/input/**/EN_Card_Data.csv", recursive=True):
    with open(p, newline="", encoding="utf-8") as f:
        CSV_ROWS = list(_csv.DictReader(f))
    break
print("Card metadata rows:", len(CSV_ROWS))

# %% [notebook cell 5]
DECK = [
    (722, 4, 'Snover', 'POKEMON'),
    (723, 3, 'Mega Abomasnow ex', 'POKEMON'),
    (721, 4, 'Kyogre', 'POKEMON'),
    (140, 2, 'Fezandipiti ex', 'POKEMON'),
    (1227, 4, "Lillie's Determination", 'SUPPORTER'),
    (1229, 2, "Wally's Compassion", 'SUPPORTER'),
    (1205, 2, 'Cyrano', 'SUPPORTER'),
    (1192, 2, 'Carmine', 'SUPPORTER'),
    (1182, 2, "Boss's Orders", 'SUPPORTER'),
    (1198, 1, 'Crispin', 'SUPPORTER'),
    (1158, 1, 'Maximum Belt', 'ITEM'),
    (1145, 4, 'Mega Signal', 'ITEM'),
    (1121, 4, 'Ultra Ball', 'ITEM'),
    (1123, 3, 'Switch', 'ITEM'),
    (1097, 3, 'Night Stretcher', 'ITEM'),
    (1118, 3, 'Energy Retrieval', 'ITEM'),
    (1262, 2, 'Surfing Beach', 'STADIUM'),
    (3, 14, 'Basic {W} Energy', 'ENERGY'),
]
BASIC_IDS = [140, 721, 722]

# Write deck.csv (the 60 card IDs, one per line) next to the agent.
def deck_ids():
    out = []
    for cid, n, _name, _b in DECK:
        out += [cid] * n
    return out

IDS = deck_ids()
assert len(IDS) == 60, f"deck must be 60 cards, got {len(IDS)}"
with open("deck.csv", "w") as f:
    f.write("\n".join(str(i) for i in IDS) + "\n")

# Composition + deck-building legality checks.
buckets = Counter(b for _c, _n, _na, b in DECK)
n_basics = sum(n for cid, n, _na, _b in DECK if cid in BASIC_IDS)
ace = [name for cid, n, name, _b in DECK if getattr(CARDS.get(cid), "aceSpec", False)]
print("Composition:", dict(buckets))
print("Basic Pokemon:", n_basics)
print("ACE SPEC cards (max 1 allowed):", ace)
assert len(ace) <= 1, "more than one ACE SPEC!"
print("\nDecklist:")
for cid, n, name, b in DECK:
    print(f"  {n}x  {name:24} (id {cid}, {b.lower()})")

# %% [notebook cell 7]
# Opening-hand consistency, computed on the real 60-card list.
from math import comb

def p_no_basic(n_basic, hand=7, deck=60):
    return comb(deck - n_basic, hand) / comb(deck, hand)

print(f"FrostWall runs {n_basics} Basics -> mulligan probability "
      f"{100*p_no_basic(n_basics):.1f}%  (sample deck's 6 Basics -> {100*p_no_basic(6):.1f}%)")

# Monte-Carlo: probability of a functional opening.
DRAW_SEARCH = {1227, 1192, 1205, 1198, 1121, 1145, 1097, 1118}
MEGA_ENABLERS = {723, 1145, 1205}; SNOVER = 722
rng = random.Random(7)
N = 100_000
hb = hd = ml = 0
for _ in range(N):
    perm = IDS[:]; rng.shuffle(perm)
    hand, window = perm[:7], perm[:9]
    b = any(c in BASIC_IDS for c in hand)
    hb += b
    hd += b and any(c in DRAW_SEARCH for c in hand)
    ml += (SNOVER in window) and any(c in MEGA_ENABLERS for c in window)
print(f"P(>=1 Basic)              = {100*hb/N:.1f}%")
print(f"P(Basic + dig/search)     = {100*hd/N:.1f}%")
print(f"P(Mega line online by T2*)= {100*ml/N:.1f}%   (*proxy: Snover + a Mega enabler in first 9 cards)")

try:
    import matplotlib.pyplot as plt
    ks = list(range(4, 21)); ys = [100*p_no_basic(k) for k in ks]
    plt.figure(figsize=(7,4))
    plt.plot(ks, ys, color="#2b8cbe", lw=2.5)
    plt.scatter([6, n_basics], [100*p_no_basic(6), 100*p_no_basic(n_basics)],
                color=["#e7553c", "#08519c"], zorder=5)
    plt.axhspan(0, 18, color="#7fcdbb", alpha=0.15)
    plt.title("Mulligan probability vs Basic count")
    plt.xlabel("Basic Pokemon in deck"); plt.ylabel("mulligan %"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.show()
except Exception as e:
    print("(plot skipped:", e, ")")

# %% [notebook cell 9]
# Card-pool context: where Mega Abomasnow ex / Kyogre sit among Water attackers.
def best_dmg(cd):
    return max([ATTACKS[a].damage or 0 for a in (cd.attacks or []) if a in ATTACKS] or [0])
def cost_len(cd):
    return max(1, max([len(ATTACKS[a].energies or []) for a in (cd.attacks or []) if a in ATTACKS] or [1]))

from cg.api import EnergyType, CardType
water = [cd for cd in CARDS.values()
         if cd.cardType == CardType.POKEMON and cd.energyType == EnergyType.WATER and best_dmg(cd) > 0]
ranked = sorted(water, key=lambda cd: best_dmg(cd)/cost_len(cd), reverse=True)[:12]
print("Top Water attackers by damage-per-energy:")
for cd in ranked:
    star = " <-- in FrostWall" if cd.cardId in (723, 721) else ""
    print(f"  {best_dmg(cd):3}dmg / {cost_len(cd)}E | HP {cd.hp:>3} | {cd.name}{star}")

# %% [notebook cell 11]
VALUE_NET_SOURCE = r'''
"""Learned value head for FrostWall (AlphaZero-lite scaling path).

This is the *inference* side, shipped with the agent. It is intentionally
dependency-free: features and the forward pass are pure Python, and trained
weights are loaded from a small JSON file (`value_weights.json`). When no weights
are present, the agent simply keeps its hand-crafted evaluation -- so shipping
this file can never hurt; it only adds upside once a model has been trained.

Training (which needs the engine) happens on Kaggle: see
`analysis/train_value_net.py` / the notebook's optional training section. Self-play
games provide (state -> final outcome) pairs; the model regresses board features to
the game result in [-1, 1]; the trained value then replaces the heuristic at ISMCTS
leaves, and the loop can be iterated (better value -> better search -> better data).
"""
import os
import json
import math

# Fixed feature order. Stored in the weights too, and re-checked on load, so a
# stale model can never be silently mis-applied.
FEATURE_NAMES = [
    "bias",
    "prize_diff", "my_prize_rem", "opp_prize_rem",
    "my_board_hp", "opp_board_hp",
    "my_active_hp", "opp_active_hp",
    "my_active_hpfrac", "opp_active_hpfrac",
    "my_active_energy", "opp_active_energy",
    "my_bench", "opp_bench",
    "my_threat", "opp_threat",
    "my_has_active", "opp_has_active",
    "my_active_ex", "opp_active_ex",
    "my_active_mega", "opp_active_mega",
    "my_hand", "opp_hand",
    "turn", "to_move_me",
]
N_FEATURES = len(FEATURE_NAMES)


def build_card_info(all_card_data, all_attack):
    """Static per-card info used by feature extraction. Built once from the engine
    on both the training and inference sides so features are identical."""
    attacks = {a.attackId: a for a in all_attack()}
    info = {}
    for cd in all_card_data():
        bdmg = 0
        for aid in (getattr(cd, "attacks", None) or []):
            at = attacks.get(aid)
            if at and at.damage and at.damage > bdmg:
                bdmg = at.damage
        info[cd.cardId] = {
            "hp": cd.hp or 0,
            "ex": bool(getattr(cd, "ex", False)),
            "mega": bool(getattr(cd, "megaEx", False)),
            "bdmg": bdmg,
        }
    return info


def _active(player):
    a = getattr(player, "active", None) or []
    return a[0] if len(a) > 0 and a[0] is not None else None


def _board_hp(player):
    tot = 0
    ac = _active(player)
    if ac is not None:
        tot += getattr(ac, "hp", 0) or 0
    for p in (getattr(player, "bench", None) or []):
        tot += getattr(p, "hp", 0) or 0
    return tot


def extract_features(state, our_index, card_info):
    """Map an engine State (from our point of view) to the fixed feature vector.
    Defensive: any missing field contributes 0. Never raises."""
    f = [0.0] * N_FEATURES
    try:
        idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        players = state.players
        me, opp = players[our_index], players[1 - our_index]
        f[idx["bias"]] = 1.0
        my_rem = len(getattr(me, "prize", []) or [])
        op_rem = len(getattr(opp, "prize", []) or [])
        f[idx["prize_diff"]] = (op_rem - my_rem) / 6.0
        f[idx["my_prize_rem"]] = my_rem / 6.0
        f[idx["opp_prize_rem"]] = op_rem / 6.0
        f[idx["my_board_hp"]] = _board_hp(me) / 1000.0
        f[idx["opp_board_hp"]] = _board_hp(opp) / 1000.0
        f[idx["my_bench"]] = len(getattr(me, "bench", None) or []) / 5.0
        f[idx["opp_bench"]] = len(getattr(opp, "bench", None) or []) / 5.0
        f[idx["my_hand"]] = (getattr(me, "handCount", 0) or 0) / 10.0
        f[idx["opp_hand"]] = (getattr(opp, "handCount", 0) or 0) / 10.0
        f[idx["turn"]] = (getattr(state, "turn", 0) or 0) / 20.0
        f[idx["to_move_me"]] = 1.0 if getattr(state, "yourIndex", our_index) == our_index else 0.0

        for who, pl, pre in (("me", me, "my_"), ("opp", opp, "opp_")):
            ac = _active(pl)
            if ac is None:
                continue
            f[idx[pre + "has_active"]] = 1.0
            hp = getattr(ac, "hp", 0) or 0
            mhp = getattr(ac, "maxHp", 0) or 0
            f[idx[pre + "active_hp"]] = hp / 400.0
            f[idx[pre + "active_hpfrac"]] = (hp / mhp) if mhp else 0.0
            f[idx[pre + "active_energy"]] = len(getattr(ac, "energies", None) or []) / 4.0
            ci = card_info.get(getattr(ac, "id", None), None)
            if ci:
                f[idx[pre + "threat"]] = ci["bdmg"] / 300.0
                f[idx[pre + "active_ex"]] = 1.0 if ci["ex"] else 0.0
                f[idx[pre + "active_mega"]] = 1.0 if ci["mega"] else 0.0
    except Exception:
        pass
    return f


class ValueModel:
    """Tiny linear or 1-hidden-layer MLP. Pure-Python forward pass (no numpy)."""

    def __init__(self, data):
        self.arch = data.get("arch", "linear")
        self.feat = data.get("feat_names", FEATURE_NAMES)
        self.W = data["W"]
        self.b = data.get("b", 0.0)
        self.W2 = data.get("W2")
        self.b2 = data.get("b2", 0.0)

    def predict(self, x):
        """Return a scalar in (-1, 1): the expected game outcome from our view."""
        try:
            if self.arch == "mlp" and self.W2 is not None:
                hidden = []
                for j in range(len(self.b)):
                    s = self.b[j]
                    col = self.W[j]   # W stored as [hidden][features]
                    for i in range(len(x)):
                        s += col[i] * x[i]
                    hidden.append(s if s > 0 else 0.0)  # relu
                v = self.b2
                for j in range(len(hidden)):
                    v += self.W2[j] * hidden[j]
                return math.tanh(v)
            # linear
            v = self.b
            for i in range(len(x)):
                v += self.W[i] * x[i]
            return math.tanh(v)
        except Exception:
            return 0.0


def _weights_path():
    for p in ("value_weights.json", "/kaggle_simulations/agent/value_weights.json"):
        if os.path.exists(p):
            return p
    return None


def load_model():
    """Load the trained model if a weights file is present, else None."""
    p = _weights_path()
    if p is None:
        return None
    try:
        with open(p) as f:
            data = json.load(f)
        if data.get("feat_names") and len(data["feat_names"]) != N_FEATURES:
            return None  # stale / incompatible feature set
        return ValueModel(data)
    except Exception:
        return None

'''
MAIN_PY_SOURCE = r'''
"""FrostWall agent — a safety-first, two-layer policy for the PTCG AI Battle.

The engine only ever offers *legal* options, so the agent never has to check
legality (energy cost, evolution timing, ...). It only has to *choose well* among
the offered options. The design has two layers:

  Layer 0 — Robust heuristic (this whole file's `choose`):
    A typed, context-aware policy that maps every SelectContext to a sensible
    pick. It is wrapped end-to-end in try/except and a final legality re-validation,
    so it can never crash and never returns an illegal selection.

  Layer 1 — Determinized forward search / PIMC (`plan_with_search`):
    At a MAIN decision, we use the engine's official forward model
    (search_begin / search_step) to roll the *rest of our own turn* forward under
    the heuristic as the rollout policy, for each candidate macro-action, over a
    few determinizations of the hidden information. We keep the action whose
    average end-of-turn evaluation is best.

    Crucially, Layer 1 only *re-ranks the same legal options* Layer 0 already
    trusts. If the forward model is unavailable, errors, or the per-move time
    budget is exceeded, we transparently fall back to Layer 0. Layer 1 can
    improve the play; it can never break it.

Single-game game plan (FrostWall, Mega Abomasnow ex / Kyogre, Water):
  - Setup: best Basic attacker Active, fill the Bench with the best Basics.
  - Turn: useful abilities -> draw/search Supporter -> evolve -> bench Basics ->
          attach Energy/Tool to the attacker -> attack.
  - Attack: maximise effective damage (KO first), Weakness x2 / Resistance -30.
"""

import os
import time
import math
import random

from cg.api import (
    to_observation_class,
    all_card_data,
    all_attack,
    OptionType,
    AreaType,
    CardType,
    SelectContext,
)

# Layer-1 forward model. Imported defensively: if anything is missing we simply
# run as the pure (already strong) heuristic.
try:
    from cg.api import search_begin, search_step, search_end, search_release
    _SEARCH_IMPORTED = True
except Exception:  # pragma: no cover
    _SEARCH_IMPORTED = False

# Optional learned value head (AlphaZero-lite). With no trained weights present
# the agent keeps its hand-crafted evaluation, so this import can never hurt.
try:
    import value_net
    _VALUE_NET_IMPORTED = True
except Exception:
    _VALUE_NET_IMPORTED = False

# --------------------------------------------------------------------------- #
# Tunable constants
# --------------------------------------------------------------------------- #
GO_FIRST = True            # take the first turn (an evolution deck wants the setup)
CHOOSE_HEADS = True        # default coin call
MAX_TURN_ACTIONS = 40      # anti-loop guard (repeatable abilities)
WEAKNESS_MULT = 2
RESISTANCE_VALUE = 30
# Supporters that fully heal a Mega ex but return its Energy -> only worth playing
# on a meaningfully damaged Mega, never on a healthy one (would waste the Energy).
HEAL_MEGA_SUPPORTERS = {1229}      # Wally's Compassion
HEAL_MEGA_MIN_DAMAGE = 120         # damage threshold that makes the heal worth it

# Layer-1 search controls (kept conservative; search is an optional improver).
ENABLE_SEARCH = True
SEARCH_MODE = "pimc1"      # "ismcts" | "pimc1" | "off". PIMC-1 won the on-engine
                           # ablation (beats heuristic 66.7%, beats ISMCTS 56.7%) and
                           # is ~6x faster; ISMCTS is iteration-starved at this budget.
PER_CALL_BUDGET = 0.35     # seconds of wall-clock allowed for search per decision
GAME_SEARCH_BUDGET = 20.0  # cumulative search seconds allowed per game
MAX_CANDIDATES = 4         # PIMC-1: how many root macro-actions to roll out
N_DETERMINIZATIONS = 2     # PIMC-1: hidden-state samples averaged per candidate
ROLLOUT_STEPS = 80         # max engine steps in one turn rollout (loop guard)
ISMCTS_C = 0.7             # UCB exploration constant for ISMCTS
ISMCTS_MAX_ITERS = 64      # max determinized iterations per ISMCTS decision
ISMCTS_MAX_DEPTH = 12      # max MAIN decisions deep before falling to rollout
OPP_REPLY_PLIES = 1        # roll out this many opponent reply turns before evaluating
                           # (1 = depth-2: see whether we leave ourselves open to a KO)
ISMCTS_PW_C = 2.0          # progressive widening: edges expanded ~ C * visits^alpha
ISMCTS_PW_ALPHA = 0.5      # progressive widening exponent

# search value-function weights
W_PRIZE = 1000.0
W_HP = 1.0
W_THREAT = 0.5
W_ENERGY = 5.0
W_NO_ACTIVE = -4000.0

# --------------------------------------------------------------------------- #
# Static card data (loaded once)
# --------------------------------------------------------------------------- #
CARDS = {}                  # cardId -> CardData
ATTACKS = {}                # attackId -> Attack
EVOLVES_FROM_NAME = {}      # name -> [cardId that evolve from this name]
BASIC_ENERGY_BY_TYPE = {}  # EnergyType -> a basic-energy cardId (for opp belief fill)
CARD_INFO = {}              # cardId -> {hp, ex, mega, bdmg} for value-net features
VALUE_MODEL = None          # loaded learned value head, or None
USE_LEARNED_VALUE = False   # auto-enabled when trained weights are present


def _load_static_data():
    global CARDS, ATTACKS, EVOLVES_FROM_NAME, BASIC_ENERGY_BY_TYPE
    global CARD_INFO, VALUE_MODEL, USE_LEARNED_VALUE
    try:
        for cd in all_card_data():
            CARDS[cd.cardId] = cd
        for at in all_attack():
            ATTACKS[at.attackId] = at
        for cd in CARDS.values():
            ef = getattr(cd, "evolvesFrom", None)
            if ef:
                EVOLVES_FROM_NAME.setdefault(ef, []).append(cd.cardId)
            if cd.cardType == CardType.BASIC_ENERGY and getattr(cd, "energyType", None) is not None:
                BASIC_ENERGY_BY_TYPE.setdefault(cd.energyType, cd.cardId)
    except Exception:
        pass
    # Learned value head (optional): build features lookup + load weights if any.
    if _VALUE_NET_IMPORTED:
        try:
            CARD_INFO = value_net.build_card_info(all_card_data, all_attack)
            VALUE_MODEL = value_net.load_model()
            USE_LEARNED_VALUE = VALUE_MODEL is not None
        except Exception:
            VALUE_MODEL, USE_LEARNED_VALUE = None, False


_load_static_data()

_DECK_CACHE = None
_GAME_SEARCH_SPENT = 0.0  # reset lazily when a new game is detected (turn <= 1)


# --------------------------------------------------------------------------- #
# Deck reading
# --------------------------------------------------------------------------- #
def read_deck_csv():
    global _DECK_CACHE
    if _DECK_CACHE is not None:
        return list(_DECK_CACHE)
    file_path = "deck.csv"
    if not os.path.exists(file_path):
        file_path = "/kaggle_simulations/agent/" + file_path
    with open(file_path, "r") as f:
        csv = f.read().split("\n")
    deck = [int(csv[i]) for i in range(60)]
    _DECK_CACHE = list(deck)
    return deck


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def cd_of(card_id):
    return CARDS.get(card_id)


def is_basic_pokemon(card_id):
    cd = cd_of(card_id)
    return cd is not None and cd.cardType == CardType.POKEMON and getattr(cd, "basic", False)


def best_own_attack_damage(card_id):
    """Best raw damage among a card's own attacks."""
    cd = cd_of(card_id)
    if cd is None:
        return 0
    best = 0
    for aid in getattr(cd, "attacks", []) or []:
        at = ATTACKS.get(aid)
        if at and at.damage and at.damage > best:
            best = at.damage
    return best


def evolution_potential(card_id, depth=0):
    """Best damage reachable by evolving this card (recursive)."""
    cd = cd_of(card_id)
    if cd is None or depth > 3:
        return 0
    best = 0
    for nxt in EVOLVES_FROM_NAME.get(cd.name, []):
        dmg = best_own_attack_damage(nxt)
        deeper = evolution_potential(nxt, depth + 1)
        best = max(best, dmg, deeper)
    return best


def setup_value(card_id):
    """Quality of a Basic at game start (Active / Bench)."""
    cd = cd_of(card_id)
    if cd is None:
        return 0.0
    v = (cd.hp or 0) / 10.0
    v += best_own_attack_damage(card_id) * 0.20
    v += evolution_potential(card_id) * 0.25
    if getattr(cd, "ex", False):
        v += 5
    return v


def keep_value(card_id):
    """How much we want to keep this card in hand (high = precious)."""
    cd = cd_of(card_id)
    if cd is None:
        return 4.0
    ct = cd.cardType
    if ct == CardType.POKEMON:
        v = 8 + (cd.hp or 0) / 50.0
        if getattr(cd, "ex", False):
            v += 3
        return v
    if ct == CardType.SUPPORTER:
        return 6.0
    if ct == CardType.ITEM:
        return 5.0
    if ct == CardType.TOOL:
        return 4.5
    if ct == CardType.STADIUM:
        return 4.0
    if ct in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
        return 3.0
    return 4.0


def effective_damage(attacker_cd, attack, defender_cd):
    """Effective damage (Weakness x2, Resistance -RESISTANCE_VALUE)."""
    if attack is None:
        return 0
    dmg = attack.damage or 0
    if dmg <= 0:
        return dmg
    if defender_cd is not None and attacker_cd is not None:
        w = getattr(defender_cd, "weakness", None)
        if w is not None and w == attacker_cd.energyType:
            dmg *= WEAKNESS_MULT
        r = getattr(defender_cd, "resistance", None)
        if r is not None and r == attacker_cd.energyType:
            dmg = max(0, dmg - RESISTANCE_VALUE)
    return dmg


# --------------------------------------------------------------------------- #
# State access
# --------------------------------------------------------------------------- #
def my_opp_states(obs):
    st = obs.current
    me = st.players[st.yourIndex]
    opp = st.players[1 - st.yourIndex]
    return st, me, opp


def first_pokemon(state_player):
    """Active Pokemon (or None)."""
    act = getattr(state_player, "active", None)
    if act and len(act) > 0 and act[0] is not None:
        return act[0]
    return None


def find_option(sel, opt_type):
    for i, o in enumerate(sel.option):
        if o.type == opt_type:
            return i
    return None


# --------------------------------------------------------------------------- #
# Main action scoring (MAIN context)
# --------------------------------------------------------------------------- #
def _hand_card_id(me, idx):
    hand = getattr(me, "hand", None)
    if hand and 0 <= idx < len(hand):
        return hand[idx].id
    return None


def _has_damaged_mega(me, min_dmg=HEAL_MEGA_MIN_DAMAGE):
    """True if we have a Mega ex in play with at least `min_dmg` damage on it."""
    for grp in (getattr(me, "active", None) or []) + (getattr(me, "bench", None) or []):
        if grp is None:
            continue
        cd = cd_of(grp.id)
        if cd is not None and getattr(cd, "megaEx", False):
            hp = getattr(grp, "hp", 0) or 0
            mhp = getattr(grp, "maxHp", 0) or 0
            if mhp and (mhp - hp) >= min_dmg:
                return True
    return False


def score_main_option(opt, obs, me, opp):
    t = opt.type

    if t == OptionType.ABILITY:
        return 100.0

    if t == OptionType.PLAY:
        cid = _hand_card_id(me, opt.index if opt.index is not None else -1)
        cd = cd_of(cid) if cid is not None else None
        if cd is None:
            return 60.0
        ct = cd.cardType
        if cid in HEAL_MEGA_SUPPORTERS:
            # full heal is huge when the wall is hurt, but wasteful otherwise
            return 95.0 if _has_damaged_mega(me) else 22.0
        if ct == CardType.SUPPORTER:
            return 92.0
        if ct == CardType.POKEMON:
            return 72.0
        if ct == CardType.ITEM:
            return 55.0
        if ct == CardType.STADIUM:
            return 45.0
        return 55.0

    if t == OptionType.EVOLVE:
        # evolving the Active is prioritised (we power up what attacks)
        return 84.0 if opt.inPlayArea == AreaType.ACTIVE else 80.0

    if t == OptionType.ATTACH:
        # attach (energy or tool), preferring the Active
        return 64.0 if opt.inPlayArea == AreaType.ACTIVE else 60.0

    if t == OptionType.RETREAT:
        asleep = bool(getattr(me, "asleep", False))
        paralyzed = bool(getattr(me, "paralyzed", False))
        confused = bool(getattr(me, "confused", False))
        bench = getattr(me, "bench", None) or []
        if not bench:
            return 4.0
        if asleep or paralyzed:
            return 70.0
        if confused:
            return 50.0
        return 4.0

    if t == OptionType.ATTACK:
        # base 30 (< setup, > END) plus a small tie-breaker for damage / KO
        active = first_pokemon(me)
        defender = first_pokemon(opp)
        at = ATTACKS.get(opt.attackId)
        eff = effective_damage(cd_of(active.id) if active else None,
                               at,
                               cd_of(defender.id) if defender else None)
        ko = defender is not None and eff >= (defender.hp or 0) and eff > 0
        return 30.0 + min(eff, 9000) / 1000.0 + (0.9 if ko else 0.0)

    if t == OptionType.DISCARD:
        return 15.0

    if t == OptionType.END:
        return 10.0

    return 20.0


def main_action(obs, sel):
    st, me, opp = my_opp_states(obs)

    # anti-loop guard: too many actions this turn -> conclude (attack / end)
    if (getattr(st, "turnActionCount", 0) or 0) > MAX_TURN_ACTIONS:
        idx = find_option(sel, OptionType.ATTACK)
        if idx is None:
            idx = find_option(sel, OptionType.END)
        return [idx if idx is not None else 0]

    best_i, best_s = 0, -1e9
    for i, o in enumerate(sel.option):
        try:
            s = score_main_option(o, obs, me, opp)
        except Exception:
            s = 20.0
        if s > best_s:
            best_s, best_i = s, i
    return [best_i]


# --------------------------------------------------------------------------- #
# Card selections: best attacker / cards to keep / targets
# --------------------------------------------------------------------------- #
def _option_card_id(opt, obs):
    """Resolve the cardId behind a CARD option, depending on its zone."""
    if opt.cardId:
        return opt.cardId
    st, me, opp = my_opp_states(obs)
    area = opt.area
    pidx = opt.playerIndex if opt.playerIndex is not None else st.yourIndex
    player = st.players[pidx] if pidx is not None and pidx < len(st.players) else me
    idx = opt.index if opt.index is not None else -1
    try:
        if area == AreaType.HAND:
            h = getattr(player, "hand", None) or []
            return h[idx].id if 0 <= idx < len(h) else None
        if area == AreaType.ACTIVE:
            p = first_pokemon(player)
            return p.id if p else None
        if area == AreaType.BENCH:
            b = getattr(player, "bench", None) or []
            return b[idx].id if 0 <= idx < len(b) else None
        if area == AreaType.DISCARD:
            d = getattr(player, "discard", None) or []
            return d[idx].id if 0 <= idx < len(d) else None
        if area == AreaType.LOOKING:
            look = getattr(st, "looking", None) or []
            c = look[idx] if 0 <= idx < len(look) else None
            return c.id if c else None
    except Exception:
        return None
    return None


def _need_aware_card_score(card_id, obs):
    """Utility of a card to take into hand (search / draw)."""
    cd = cd_of(card_id)
    if cd is None:
        return 1.0
    _, me, _ = my_opp_states(obs)
    base = keep_value(card_id)
    active = first_pokemon(me)
    bench = getattr(me, "bench", None) or []
    if cd.cardType == CardType.POKEMON:
        if len(bench) <= 1:
            base += 4
        if getattr(cd, "basic", False):
            base += 2
    if cd.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
        if active is not None and len(getattr(active, "energies", []) or []) < 2:
            base += 5
    return base


def pick_best_cards(sel, obs, key, take):
    """Pick `take` options maximising key(card_id)."""
    scored = []
    for i, o in enumerate(sel.option):
        cid = _option_card_id(o, obs)
        scored.append((key(cid) if cid is not None else 0.0, i))
    scored.sort(reverse=True)
    n = min(max(take, 0), len(scored))
    return sorted(idx for _, idx in scored[:n]) or ([0] if sel.minCount > 0 else [])


def pick_worst_cards(sel, obs, key, take):
    scored = []
    for i, o in enumerate(sel.option):
        cid = _option_card_id(o, obs)
        scored.append((key(cid) if cid is not None else 0.0, i))
    scored.sort()
    n = min(max(take, 0), len(scored))
    return sorted(idx for _, idx in scored[:n]) or ([0] if sel.minCount > 0 else [])


def opponent_target_score(opt, obs):
    """For placing damage: hit what we can KO / ex / lowest HP."""
    st, me, opp = my_opp_states(obs)
    area = opt.area
    try:
        if area == AreaType.ACTIVE:
            p = first_pokemon(opp)
        elif area == AreaType.BENCH:
            b = getattr(opp, "bench", None) or []
            p = b[opt.index] if opt.index is not None and opt.index < len(b) else None
        else:
            p = None
    except Exception:
        p = None
    if p is None:
        return 0.0
    cd = cd_of(p.id)
    hp = p.hp or 0
    score = 1000.0 / (hp + 1)            # the lower the HP, the closer to a KO
    if cd is not None and getattr(cd, "ex", False):
        score += 50                       # prioritise ex (2+ prizes)
    if area == AreaType.ACTIVE:
        score += 20
    return score


# --------------------------------------------------------------------------- #
# Choice by context (Layer 0 heuristic)
# --------------------------------------------------------------------------- #
def choose(obs, sel):
    ctx = sel.context
    mn, mx = sel.minCount, sel.maxCount
    n = len(sel.option)

    if ctx == SelectContext.MAIN:
        return main_action(obs, sel)

    if ctx == SelectContext.IS_FIRST:
        idx = find_option(sel, OptionType.YES if GO_FIRST else OptionType.NO)
        return [idx if idx is not None else 0]

    if ctx == SelectContext.MULLIGAN:
        _, me, _ = my_opp_states(obs)
        hand = getattr(me, "hand", None) or []
        has_basic = any(is_basic_pokemon(c.id) for c in hand)
        want = OptionType.NO if has_basic else OptionType.YES
        idx = find_option(sel, want)
        return [idx if idx is not None else 0]

    if ctx == SelectContext.COIN_HEAD:
        idx = find_option(sel, OptionType.YES if CHOOSE_HEADS else OptionType.NO)
        return [idx if idx is not None else 0]

    if ctx in (SelectContext.ACTIVATE, SelectContext.FIRST_EFFECT,
               SelectContext.MORE_DEVOLVE):
        idx = find_option(sel, OptionType.YES)
        return [idx if idx is not None else 0]

    if ctx == SelectContext.SETUP_ACTIVE_POKEMON:
        return pick_best_cards(sel, obs, lambda c: setup_value(c), 1)

    if ctx == SelectContext.SETUP_BENCH_POKEMON:
        return pick_best_cards(sel, obs, lambda c: setup_value(c), mx)

    if ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        return pick_best_cards(sel, obs,
                               lambda c: (cd_of(c).hp or 0) / 10.0 + best_own_attack_damage(c) * 0.2
                               if cd_of(c) else 0.0,
                               max(1, mn))

    if ctx in (SelectContext.TO_BENCH, SelectContext.TO_FIELD):
        return pick_best_cards(sel, obs, lambda c: setup_value(c), mx if mx else max(1, mn))

    if ctx == SelectContext.TO_HAND:
        take = mx if mx else max(1, mn)
        return pick_best_cards(sel, obs, lambda c: _need_aware_card_score(c, obs), take)

    if ctx in (SelectContext.DISCARD, SelectContext.TO_DECK,
               SelectContext.TO_DECK_BOTTOM, SelectContext.TO_PRIZE,
               SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
        take = mn if mn > 0 else 0
        return pick_worst_cards(sel, obs, keep_value, take)

    if ctx == SelectContext.NOT_MOVE:
        return pick_best_cards(sel, obs, keep_value, mx if mx else max(1, mn))

    if ctx in (SelectContext.DAMAGE, SelectContext.DAMAGE_COUNTER,
               SelectContext.DAMAGE_COUNTER_ANY, SelectContext.EFFECT_TARGET,
               SelectContext.DEVOLVE, SelectContext.DISABLE_ATTACK):
        take = max(1, mn) if mn > 0 else (1 if mx else 0)
        scored = sorted(((opponent_target_score(o, obs), i)
                         for i, o in enumerate(sel.option)), reverse=True)
        n_take = min(take if take else mx, len(scored))
        return sorted(i for _, i in scored[:max(1, n_take)])

    if ctx in (SelectContext.HEAL, SelectContext.REMOVE_DAMAGE_COUNTER):
        def heal_key(c):
            cd = cd_of(c)
            return (cd.hp or 0) / 50.0 + (3 if cd and getattr(cd, "ex", False) else 0) if cd else 0.0
        return pick_best_cards(sel, obs, heal_key, max(1, mn) if mn else (1 if mx else 0))

    if ctx in (SelectContext.EVOLVES_FROM, SelectContext.EVOLVES_TO,
               SelectContext.EVOLVE, SelectContext.ATTACH_FROM, SelectContext.ATTACH_TO):
        return pick_best_cards(sel, obs,
                               lambda c: (best_own_attack_damage(c) + (cd_of(c).hp or 0) / 10.0)
                               if cd_of(c) else 0.0,
                               max(1, mn))

    if ctx == SelectContext.DETACH_FROM:
        return pick_worst_cards(sel, obs, keep_value, max(1, mn))

    if ctx == SelectContext.ATTACK:
        _, me, opp = my_opp_states(obs)
        active = first_pokemon(me)
        defender = first_pokemon(opp)
        best_i, best_e = 0, -1.0
        for i, o in enumerate(sel.option):
            at = ATTACKS.get(o.attackId)
            e = effective_damage(cd_of(active.id) if active else None, at,
                                 cd_of(defender.id) if defender else None)
            if e > best_e:
                best_e, best_i = e, i
        return [best_i]

    if ctx in (SelectContext.DRAW_COUNT, SelectContext.DAMAGE_COUNTER_COUNT,
               SelectContext.REMOVE_DAMAGE_COUNTER_COUNT):
        best_i, best_v = 0, -1
        for i, o in enumerate(sel.option):
            v = o.number if o.number is not None else 0
            if v > best_v:
                best_v, best_i = v, i
        return [best_i]

    if ctx in (SelectContext.DISCARD_ENERGY, SelectContext.DISCARD_ENERGY_CARD,
               SelectContext.TO_HAND_ENERGY, SelectContext.TO_DECK_ENERGY,
               SelectContext.SWITCH_ENERGY, SelectContext.SWITCH_ENERGY_CARD,
               SelectContext.DISCARD_TOOL_CARD):
        take = max(1, mn) if mn else (1 if mx and ctx in (SelectContext.DISCARD_ENERGY,
                                                          SelectContext.DISCARD_ENERGY_CARD) else 0)
        if take == 0:
            return [] if mn == 0 else list(range(mn))
        return list(range(min(take, n)))

    if ctx in (SelectContext.AFFECT_SPECIAL_CONDITION,
               SelectContext.RECOVER_SPECIAL_CONDITION):
        # priority to the most crippling conditions
        prio = {2: 5, 3: 5, 4: 4, 0: 2, 1: 2}  # SLEEP/PARALYZE > CONFUSE > POISON/BURN
        best_i, best_v = 0, -1
        for i, o in enumerate(sel.option):
            v = prio.get(o.specialConditionType, 1)
            if v > best_v:
                best_v, best_i = v, i
        return [best_i]

    return safe_fallback(sel)


def safe_fallback(sel):
    n = len(sel.option)
    mn = sel.minCount or 0
    if n == 0:
        return []
    k = min(max(mn, 0), n)
    return list(range(k))


# --------------------------------------------------------------------------- #
# Layer 1 — Determinized forward search (PIMC turn planner)
# --------------------------------------------------------------------------- #
def _multiset_ids_in_play(player, ids):
    """Collect every card id visible to us for one player into `ids` (a list)."""
    groups = list(getattr(player, "active", None) or [])
    groups += list(getattr(player, "bench", None) or [])
    for grp in groups:
        if grp is None:
            continue
        ids.append(grp.id)
        for c in (getattr(grp, "energyCards", None) or []):
            ids.append(c.id)
        for c in (getattr(grp, "tools", None) or []):
            ids.append(c.id)
        for c in (getattr(grp, "preEvolution", None) or []):
            ids.append(c.id)
    for c in (getattr(player, "discard", None) or []):
        ids.append(c.id)


def _sample_determinization(obs, rng):
    """Build a consistent hidden-state guess for search_begin.

    We know our own 60-card list, so our unseen pool (deck + prizes) is the deck
    minus everything currently visible to us. The opponent's list is unknown, so
    we fill their hidden zones with valid placeholder ids drawn from our own deck
    (guaranteed legal ids, contains Basics). For an end-of-*our*-turn evaluation
    the opponent's hidden cards barely matter, which is exactly why this planner
    is robust to not knowing the opponent's deck.
    """
    from collections import Counter
    st = obs.current
    yi = st.yourIndex
    me = st.players[yi]
    opp = st.players[1 - yi]

    full = list(read_deck_csv())
    pool = Counter(full)

    visible = []
    if getattr(me, "hand", None):
        visible.extend(c.id for c in me.hand)
    _multiset_ids_in_play(me, visible)
    for vid in visible:
        if pool.get(vid, 0) > 0:
            pool[vid] -= 1

    unseen = []
    for cid, c in pool.items():
        unseen.extend([cid] * c)
    rng.shuffle(unseen)

    deck_count = max(0, int(getattr(me, "deckCount", 0) or 0))
    prize_count = len(getattr(me, "prize", []) or [])
    while len(unseen) < deck_count + prize_count:
        unseen.append(3)  # basic Water energy id (always valid)
    your_deck = unseen[:deck_count]
    your_prize = unseen[deck_count:deck_count + prize_count]

    # Belief-aware opponent fill: bias the opponent's hidden cards toward what the
    # board reveals (their primary energy type + their attacker line), so the
    # opponent's *reply* in a depth-2 rollout is a realistic threat rather than
    # an inert random hand. This is a lightweight determinization-weighting in the
    # spirit of particle-filter opponent modeling for imperfect-information search.
    opp_pool, opp_basic = _opp_belief_pool(opp, full)
    opp_deck_count = max(0, int(getattr(opp, "deckCount", 0) or 0))
    opp_prize_count = len(getattr(opp, "prize", []) or [])
    opp_hand_count = max(0, int(getattr(opp, "handCount", 0) or 0))

    def fill(k):
        return [opp_pool[rng.randrange(len(opp_pool))] for _ in range(k)] if k else []

    opp_deck = fill(opp_deck_count)
    if opp_deck:
        opp_deck[0] = opp_basic  # guarantee at least one Basic Pokemon in their deck

    opp_active = []
    oa = getattr(opp, "active", None) or []
    if len(oa) > 0 and oa[0] is None:
        opp_active = [opp_basic]  # face-down Active: predict their (inferred) Basic

    return dict(your_deck=your_deck, your_prize=your_prize,
                opponent_deck=opp_deck, opponent_prize=fill(opp_prize_count),
                opponent_hand=fill(opp_hand_count), opponent_active=opp_active)


def _opp_belief_pool(opp, our_full):
    """Return (sampling pool of plausible opponent card ids, a guaranteed Basic id),
    inferred from the opponent's visible board."""
    seen_pokemon, types = [], {}
    for grp in (getattr(opp, "active", None) or []) + (getattr(opp, "bench", None) or []):
        if grp is None:
            continue
        seen_pokemon.append(grp.id)
        cd = cd_of(grp.id)
        if cd is not None and getattr(cd, "energyType", None) is not None:
            types[cd.energyType] = types.get(cd.energyType, 0) + 1
    primary = max(types, key=types.get) if types else None
    energy_id = BASIC_ENERGY_BY_TYPE.get(primary, 3)
    opp_basic = None
    for pid in seen_pokemon:
        cd = cd_of(pid)
        if cd is not None and getattr(cd, "basic", False):
            opp_basic = pid
            break
    if opp_basic is None:
        opp_basic = 721  # a known Basic Pokemon id
    pool = [energy_id] * 6 + seen_pokemon + [opp_basic] + list(our_full)[:10]
    return (pool or [3]), opp_basic


def _heuristic_value(state, our_index):
    """Hand-crafted board evaluation (prize differential dominant)."""
    try:
        players = state.players
        me = players[our_index]
        opp = players[1 - our_index]
    except Exception:
        return 0.0

    my_prize = len(getattr(me, "prize", []) or [])
    opp_prize = len(getattr(opp, "prize", []) or [])
    v = W_PRIZE * (opp_prize - my_prize)  # fewer of MY prizes remaining = winning

    def board_hp(p):
        tot = 0
        for grp in (getattr(p, "active", None) or []):
            if grp is not None:
                tot += grp.hp or 0
        for grp in (getattr(p, "bench", None) or []):
            tot += grp.hp or 0
        return tot

    v += W_HP * (board_hp(me) - board_hp(opp))

    my_active = first_pokemon(me)
    if my_active is None:
        v += W_NO_ACTIVE
    else:
        v += W_THREAT * best_own_attack_damage(my_active.id)
        v += W_ENERGY * len(getattr(my_active, "energies", []) or [])
    return v


def _state_value(state, our_index):
    """Leaf evaluation. Terminal -> +/-1e6; otherwise the learned value head if a
    model has been trained, else the hand-crafted heuristic. Within one search all
    leaves use the same function, so the values stay comparable."""
    res = getattr(state, "result", -1) if state is not None else -1
    if res is not None and res != -1:
        if res == our_index:
            return 1e6
        if res == 2:
            return 0.0
        return -1e6
    if USE_LEARNED_VALUE and VALUE_MODEL is not None and _VALUE_NET_IMPORTED:
        try:
            x = value_net.extract_features(state, our_index, CARD_INFO)
            return 1000.0 * VALUE_MODEL.predict(x)   # scale into the heuristic's range
        except Exception:
            pass
    return _heuristic_value(state, our_index)


def _rollout_value(state, our_index, deadline, opp_plies):
    """Play out the rest of OUR turn under the heuristic, then (optionally) the
    opponent's next `opp_plies` turns, and evaluate the resulting board.

    With opp_plies=0 we evaluate the board we *hand* the opponent (robust to not
    knowing their deck). With opp_plies>=1 we also simulate their belief-sampled
    reply, so the search can avoid leaving our wall in KO range -- this is the
    depth that addresses non-locality in determinized search.
    """
    opp_turns, in_opp = 0, False
    for _ in range(ROLLOUT_STEPS):
        if time.monotonic() > deadline:
            break
        obs2 = state.observation
        cur = getattr(obs2, "current", None)
        if cur is None:
            break
        if getattr(cur, "result", -1) not in (-1, None):
            return _state_value(cur, our_index)
        sel2 = getattr(obs2, "select", None)
        if sel2 is None:
            break
        to_move = getattr(cur, "yourIndex", our_index)
        if to_move != our_index:
            if not in_opp:
                in_opp = True
                opp_turns += 1
            if opp_plies <= 0:
                return _state_value(cur, our_index)   # depth-1: stop at opponent control
        elif in_opp:
            in_opp = False
            if opp_turns >= opp_plies:
                return _state_value(cur, our_index)   # after the reply: evaluate our position
        try:
            pick = _validate(choose(obs2, sel2), sel2)   # heuristic plays both seats in rollout
        except Exception:
            pick = safe_fallback(sel2)
        state = search_step(state.searchId, pick)
    return _state_value(getattr(state.observation, "current", None), our_index)


def _finish_turn_value(state, our_index, deadline):
    """Leaf evaluation used by both PIMC-1 and ISMCTS (see OPP_REPLY_PLIES)."""
    return _rollout_value(state, our_index, deadline, OPP_REPLY_PLIES)


def _rollout_turn(root_state, first_select, our_index, deadline):
    """PIMC-1: commit `first_select`, then evaluate the resulting end-of-turn board."""
    return _finish_turn_value(search_step(root_state.searchId, first_select),
                              our_index, deadline)


def _pimc1_plan(obs, sel, heuristic_pick, our_index, deadline, rng):
    """PIMC-1: roll out the top-k candidate macro-actions over a few determinizations
    and keep the best average end-of-turn value. Returns [idx] or None."""
    st = obs.current
    me, opp = st.players[our_index], st.players[1 - our_index]
    scored = []
    for i, o in enumerate(sel.option):
        try:
            scored.append((score_main_option(o, obs, me, opp), i))
        except Exception:
            scored.append((0.0, i))
    scored.sort(reverse=True)
    cand = [i for _, i in scored[:MAX_CANDIDATES]]
    for hp in heuristic_pick:
        if hp not in cand:
            cand.append(hp)

    best_idx = heuristic_pick[0] if heuristic_pick else cand[0]
    best_val, evaluated = -1e18, False
    try:
        for ci in cand:
            if time.monotonic() > deadline:
                break
            vals = []
            for _k in range(N_DETERMINIZATIONS):
                if time.monotonic() > deadline:
                    break
                root = None
                try:
                    root = search_begin(obs, manual_coin=False, **_sample_determinization(obs, rng))
                    vals.append(_rollout_turn(root, [ci], our_index, deadline))
                except Exception:
                    pass
                finally:
                    if root is not None:
                        try:
                            search_release(root.searchId)
                        except Exception:
                            pass
            if vals:
                evaluated = True
                avg = sum(vals) / len(vals)
                if avg > best_val:
                    best_val, best_idx = avg, ci
    finally:
        try:
            search_end()
        except Exception:
            pass
    return [best_idx] if evaluated else None


# ---- Single-Observer ISMCTS (Cowling, Powley & Whitehouse 2012) ----------- #
# We build a tree of *information sets* over our own macro-turn. Each iteration
# re-determinizes the hidden state, so statistics are accumulated per
# determinization-invariant MOVE KEY rather than per option index -- this is what
# mitigates the "strategy fusion" weakness of plain determinized rollouts.
def _hand_id_at(obs, idx):
    try:
        st = obs.current
        hand = getattr(st.players[st.yourIndex], "hand", None) or []
        if idx is not None and 0 <= idx < len(hand):
            return hand[idx].id
    except Exception:
        pass
    return None


def _move_key(opt, obs):
    """A determinization-invariant identity for a MAIN option (e.g. PLAY a given
    card, ATTACH a given card here, ATTACK n) so the same move shares statistics
    across hidden-state samples AND across different action orderings."""
    t = opt.type
    if t == OptionType.ATTACK:
        return ("ATK", opt.attackId)
    if t == OptionType.PLAY:
        cid = _hand_id_at(obs, opt.index)
        return ("PLAY", cid, opt.index if cid is None else None)
    if t == OptionType.EVOLVE:
        return ("EVO", opt.inPlayArea, opt.inPlayIndex, opt.cardId)
    if t == OptionType.ATTACH:
        # identify by what is attached (hand card id) and where it goes
        return ("ATT", opt.inPlayArea, opt.inPlayIndex, _hand_id_at(obs, opt.index))
    if t == OptionType.ABILITY:
        return ("ABL", opt.area, opt.index, opt.cardId)
    if t == OptionType.RETREAT:
        return ("RET",)
    if t == OptionType.END:
        return ("END",)
    return ("T", int(t), opt.cardId, opt.attackId, opt.inPlayArea, opt.index)


def _board_sig(state, our_index):
    """A hashable signature of the *visible, decision-relevant* board, used as the
    transposition key. Hidden information (deck order) is excluded on purpose, so
    states reached by different action orderings collapse to one node -- crucial in
    PTCG, where a turn's plays/attaches commute. Returns None if unavailable."""
    try:
        def pk(p):
            if p is None:
                return None
            return (p.id, p.hp, len(getattr(p, "energies", None) or []),
                    len(getattr(p, "tools", None) or []))

        def side(pl):
            bench = tuple(sorted(pk(b) for b in (getattr(pl, "bench", None) or [])))
            return (pk(first_pokemon(pl)), bench, len(getattr(pl, "prize", []) or []))

        me = state.players[our_index]
        opp = state.players[1 - our_index]
        hand = tuple(sorted(c.id for c in (getattr(me, "hand", None) or [])))
        stadium = tuple(sorted(c.id for c in (getattr(state, "stadium", None) or [])))
        flags = (bool(getattr(state, "supporterPlayed", False)),
                 bool(getattr(state, "energyAttached", False)),
                 bool(getattr(state, "retreated", False)),
                 bool(getattr(state, "stadiumPlayed", False)))
        return (getattr(state, "yourIndex", our_index), side(me), side(opp), hand, stadium, flags)
    except Exception:
        return None


class _ISNode:
    """A transposition node: statistics live on the *edges* (move keys) so the tree
    is a DAG shared across determinizations and action orderings."""
    __slots__ = ("edgeN", "edgeW", "avail")

    def __init__(self):
        self.edgeN = {}    # move_key -> visit count
        self.edgeW = {}    # move_key -> accumulated value
        self.avail = {}    # move_key -> availability count (SO-ISMCTS denominator)


def _ismcts_select(node, avail_pairs, prior, rng):
    """Pick (key, option_index, newly_expanded) with progressive widening + a
    heuristic prior for expansion order, then UCB1 with availability counts."""
    keys = [k for k, _i in avail_pairs]
    for k in keys:
        node.avail[k] = node.avail.get(k, 0) + 1
    expanded_here = [(k, i) for k, i in avail_pairs if node.edgeN.get(k, 0) > 0]
    total = sum(node.edgeN.get(k, 0) for k in keys)
    cap = max(2, int(math.ceil(ISMCTS_PW_C * (total + 1) ** ISMCTS_PW_ALPHA)))
    untried = [(k, i) for k, i in avail_pairs if node.edgeN.get(k, 0) == 0]
    # expand a new edge (best-by-prior) while under the widening cap, or if none yet
    if untried and (len(expanded_here) < min(cap, len(keys)) or not expanded_here):
        untried.sort(key=lambda ki: prior.get(ki[0], 0.0), reverse=True)
        return untried[0][0], untried[0][1], True
    best, best_v = expanded_here[0], -1e18
    for k, i in expanded_here:
        n = node.edgeN[k]
        v = node.edgeW[k] / n + ISMCTS_C * math.sqrt(math.log(max(1, node.avail[k])) / n)
        if v > best_v:
            best_v, best = v, (k, i)
    return best[0], best[1], False


def _ismcts_iteration(root_state, our_index, deadline, rng, trans):
    state, path, value = root_state, [], 0.0
    while True:
        obs2 = state.observation
        cur = getattr(obs2, "current", None)
        if cur is None:
            break
        if getattr(cur, "result", -1) not in (-1, None):
            value = _state_value(cur, our_index)
            break
        sel2 = getattr(obs2, "select", None)
        if sel2 is None:
            value = _state_value(cur, our_index)
            break
        if getattr(cur, "yourIndex", our_index) != our_index:
            value = _state_value(cur, our_index)   # opponent to move: evaluate our board
            break
        if sel2.context != SelectContext.MAIN:
            state = search_step(state.searchId, _validate(choose(obs2, sel2), sel2))
            continue
        sig = _board_sig(cur, our_index)
        node = trans.get(sig) if sig is not None else None
        if node is None:
            node = _ISNode()
            if sig is not None:
                trans[sig] = node
        _, me_p, opp_p = my_opp_states(obs2)
        avail_pairs, prior = [], {}
        for i, o in enumerate(sel2.option):
            k = _move_key(o, obs2)
            avail_pairs.append((k, i))
            try:
                prior[k] = score_main_option(o, obs2, me_p, opp_p)
            except Exception:
                prior[k] = 0.0
        k, i, newly = _ismcts_select(node, avail_pairs, prior, rng)
        path.append((node, k))
        state = search_step(state.searchId, [i])
        if newly or len(path) >= ISMCTS_MAX_DEPTH or time.monotonic() > deadline:
            value = _finish_turn_value(state, our_index, deadline)
            break
    for nd, k in path:
        nd.edgeN[k] = nd.edgeN.get(k, 0) + 1
        nd.edgeW[k] = nd.edgeW.get(k, 0.0) + value


def _ismcts_plan(obs, sel, heuristic_pick, our_index, deadline, rng):
    """Run transposition-table SO-ISMCTS from the current MAIN decision. -> [idx] | None."""
    trans = {}
    key_to_index = {_move_key(o, obs): i for i, o in enumerate(sel.option)}
    iters = 0
    try:
        while iters < ISMCTS_MAX_ITERS and time.monotonic() < deadline:
            iters += 1
            rstate = None
            try:
                rstate = search_begin(obs, manual_coin=False, **_sample_determinization(obs, rng))
                _ismcts_iteration(rstate, our_index, deadline, rng, trans)
            except Exception:
                pass
            finally:
                if rstate is not None:
                    try:
                        search_release(rstate.searchId)
                    except Exception:
                        pass
    finally:
        try:
            search_end()
        except Exception:
            pass
    # robust choice: most-visited root edge that still maps to a real option
    root = trans.get(_board_sig(obs.current, our_index))
    if root is None or not root.edgeN:
        return None
    best, best_n = None, -1
    for k, n in root.edgeN.items():
        if k in key_to_index and n > best_n:
            best_n, best = n, k
    return [key_to_index[best]] if best is not None else None


def plan_with_search(obs, sel, heuristic_pick):
    """Layer-1 dispatcher. Re-ranks the SAME legal MAIN options via forward search
    (ISMCTS, then PIMC-1 as a fallback tier); any failure keeps the heuristic pick."""
    global _GAME_SEARCH_SPENT
    if not (ENABLE_SEARCH and _SEARCH_IMPORTED) or SEARCH_MODE == "off":
        return heuristic_pick
    if sel.context != SelectContext.MAIN or len(sel.option) < 2:
        return heuristic_pick
    if getattr(obs, "search_begin_input", None) is None:
        return heuristic_pick
    st = obs.current
    if st is None:
        return heuristic_pick
    if (getattr(st, "turn", 0) or 0) <= 1:
        _GAME_SEARCH_SPENT = 0.0  # new game: reset the per-game budget
    if _GAME_SEARCH_SPENT > GAME_SEARCH_BUDGET:
        return heuristic_pick

    our_index = st.yourIndex
    start = time.monotonic()
    deadline = start + PER_CALL_BUDGET
    rng = random.Random((getattr(st, "turn", 0) or 0) * 131 + len(sel.option))
    out = None
    try:
        if SEARCH_MODE == "ismcts":
            out = _ismcts_plan(obs, sel, heuristic_pick, our_index, deadline, rng)
        if out is None:  # ISMCTS off or inconclusive -> PIMC-1 fallback tier
            out = _pimc1_plan(obs, sel, heuristic_pick, our_index, deadline, rng)
    except Exception:
        out = None
    finally:
        _GAME_SEARCH_SPENT += time.monotonic() - start

    return out if out else heuristic_pick


# --------------------------------------------------------------------------- #
# Final legality re-validation
# --------------------------------------------------------------------------- #
def _validate(result, sel):
    n = len(sel.option)
    mn, mx = sel.minCount or 0, sel.maxCount or 0
    seen, clean = set(), []
    for x in result:
        if isinstance(x, int) and 0 <= x < n and x not in seen:
            seen.add(x)
            clean.append(x)
    if mx and len(clean) > mx:
        clean = clean[:mx]
    if len(clean) < mn:
        for i in range(n):
            if i not in seen:
                clean.append(i)
                seen.add(i)
                if len(clean) >= mn:
                    break
    return clean


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def agent(obs_dict):
    try:
        obs = to_observation_class(obs_dict)
    except Exception:
        sel = obs_dict.get("select") if isinstance(obs_dict, dict) else None
        if not sel:
            return read_deck_csv()
        n = len(sel.get("option", []))
        mn = sel.get("minCount", 0) or 0
        return list(range(min(mn, n))) if n else []

    sel = getattr(obs, "select", None)
    if sel is None:
        return read_deck_csv()

    # Layer 0: robust heuristic (always available)
    try:
        result = choose(obs, sel)
    except Exception:
        result = safe_fallback(sel)
    result = _validate(result, sel)

    # Layer 1: forward-search improver, only at MAIN decisions, never able to break
    try:
        improved = _validate(plan_with_search(obs, sel, result), sel)
        if improved:
            result = improved
    except Exception:
        pass  # keep the heuristic result

    return _validate(result, sel)

'''

# the agent imports value_net, so write it next to us before exec
open('value_net.py', 'w').write(VALUE_NET_SOURCE)
exec(MAIN_PY_SOURCE, globals())
print('agent loaded:', callable(agent), '| search:', _SEARCH_IMPORTED, '| value head:', USE_LEARNED_VALUE)

# %% [notebook cell 13]
# ---- Self-play harness over the engine -----------------------------------
def random_agent(obs):
    sel = obs.get("select")
    if not sel: return []
    n = len(sel.get("option", []))
    if n == 0: return []
    mn, mx = sel.get("minCount", 0) or 0, sel.get("maxCount", 0) or 0
    hi = min(mx, n); lo = min(mn, hi)
    k = random.randint(lo, hi) if hi >= lo else lo
    return random.sample(range(n), k) if k > 0 else []

def play_game(a0, a1, d0, d1, max_steps=8000):
    obs, sd = battle_start(d0, d1)
    if obs is None:
        return {"result": None, "status": "start_error", "steps": 0, "errs": 0}
    steps = errs = 0
    try:
        while True:
            cur = obs.get("current")
            if cur is None: return {"result": None, "status": "no_current", "steps": steps, "errs": errs}
            if cur.get("result", -1) != -1: return {"result": cur["result"], "status": "ok", "steps": steps, "errs": errs}
            sel = obs.get("select")
            if sel is None: return {"result": cur.get("result", -1), "status": "no_select", "steps": steps, "errs": errs}
            a = a0 if cur.get("yourIndex", 0) == 0 else a1
            try: choice = a(obs)
            except Exception: errs += 1; choice = random_agent(obs)
            obs = battle_select(choice); steps += 1
            if steps > max_steps: return {"result": None, "status": "timeout", "steps": steps, "errs": errs}
    finally:
        battle_finish()

def run_matches(label, a0, a1, n, deck0, deck1, side_of_interest=None):
    res = Counter(); wins = dec = errs = 0; t0 = time.time()
    for _ in range(n):
        r = play_game(a0, a1, deck0, deck1); res[r["status"]] += 1; errs += r["errs"]
        if r["status"] == "ok" and r["result"] in (0, 1):
            dec += 1
            if side_of_interest is not None and r["result"] == side_of_interest: wins += 1
    dt = time.time() - t0
    wr = (100.0*wins/dec) if (side_of_interest is not None and dec) else None
    print(f"[{label}] n={n} {dt:.1f}s errors={errs} statuses={dict(res)}"
          + (f" | winrate={wr:.1f}% ({wins}/{dec})" if wr is not None else ""))
    return wr

# %% [notebook cell 14]
# ---- Validation + 3-way ablation (off / PIMC-1 / ISMCTS) ------------------
# `agent` was exec'd into this notebook's globals, so SEARCH_MODE / ENABLE_SEARCH
# (read by the agent's Layer 1) are globals here. We flip them to A/B/C test.
def set_mode(m):
    globals()["SEARCH_MODE"] = m
    globals()["ENABLE_SEARCH"] = (m != "off")

def make_agent(m):
    def a(obs):
        set_mode(m)            # decisions are sequential, so the global is correct per call
        return agent(obs)
    return a

DECK0 = IDS
print("="*64); print("1) Each search mode vs RANDOM  (expect large, crash-free win rates)")
print("="*64)
wr_vs_random = {}
for m in ("off", "pimc1", "ismcts"):
    set_mode(m)
    wr_vs_random[m] = run_matches(f"{m:6} vs RANDOM", agent, random_agent, 20, DECK0, DECK0, side_of_interest=0)

print("\n" + "="*64); print("2) ABLATION -- does search beat the heuristic? (mirror matches)")
print("="*64)
heur_a, pimc_a, ismcts_a = make_agent("off"), make_agent("pimc1"), make_agent("ismcts")
wr_pimc = run_matches("PIMC-1(p0) vs HEUR(p1)", pimc_a, heur_a, 30, DECK0, DECK0, side_of_interest=0)
wr_ism  = run_matches("ISMCTS(p0) vs HEUR(p1)", ismcts_a, heur_a, 30, DECK0, DECK0, side_of_interest=0)
wr_ivp  = run_matches("ISMCTS(p0) vs PIMC-1(p1)", ismcts_a, pimc_a, 30, DECK0, DECK0, side_of_interest=0)

print("\n--- SUMMARY (copy into the writeup results block) ---")
print("vs RANDOM:        ", {k: (f'{v:.0f}%' if v is not None else None) for k, v in wr_vs_random.items()})
print("PIMC-1 vs HEUR:   ", f"{wr_pimc}%   (>50% = PIMC-1 helps)")
print("ISMCTS vs HEUR:   ", f"{wr_ism}%   (>50% = ISMCTS helps)")
print("ISMCTS vs PIMC-1: ", f"{wr_ivp}%   (>50% = ISMCTS > PIMC-1)")
set_mode("ismcts")

# %% [notebook cell 16]
TRAINER_SOURCE = r'''
"""Train the FrostWall learned value head ON KAGGLE (needs the engine).

Pipeline (AlphaZero-lite, value-only):
  1. self-play games with the current agent -> for every state we visit, record
     its feature vector and the player to move;
  2. label each state with that player's final game outcome in {-1, 0, +1}
     (Monte-Carlo value target);
  3. regress board features -> outcome with a tiny tanh model (numpy);
  4. save `value_weights.json`, which `value_net.py` loads at inference so the
     trained value replaces the heuristic at ISMCTS leaves.
Iterate: better value -> stronger search -> better data -> retrain.

The numpy trainer (`train_value_model`, `eval_model`) is pure and unit-testable
locally; only `collect_selfplay` / `main` need the engine.
"""
import os
import sys
import json
import glob
import random

import numpy as np

# Make value_net importable both locally (submission/) and on Kaggle.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", "submission"), "/kaggle_simulations/agent", os.getcwd()):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import value_net  # noqa: E402


# --------------------------------------------------------------------------- #
# Pure numpy trainer (no engine needed) — unit-testable locally
# --------------------------------------------------------------------------- #
def train_value_model(X, y, arch="linear", hidden=16, epochs=400, lr=0.05,
                      l2=1e-4, seed=0):
    """Regress features X (m,n) to outcomes y (m,) in [-1,1] with a tanh output.
    Returns a weights dict in the exact format value_net.ValueModel expects."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m, n = X.shape

    def adam(params):
        return [dict(m=np.zeros_like(p), v=np.zeros_like(p)) for p in params]

    if arch == "mlp":
        W1 = rng.normal(0, 0.3, size=(n, hidden))
        b1 = np.zeros(hidden)
        W2 = rng.normal(0, 0.3, size=hidden)
        b2 = 0.0
        params = [W1, b1, W2, np.array([b2])]
    else:
        W = rng.normal(0, 0.1, size=n)
        params = [W]
    st = adam(params)
    b1_, b2_ = 0.9, 0.999
    for ep in range(epochs):
        if arch == "mlp":
            W1, b1, W2, b2v = params[0], params[1], params[2], params[3][0]
            z1 = X @ W1 + b1
            h = np.maximum(0, z1)
            z = h @ W2 + b2v
            pred = np.tanh(z)
            dz = 2 * (pred - y) * (1 - pred ** 2) / m
            gW2 = h.T @ dz + 2 * l2 * W2
            gb2 = np.array([dz.sum()])
            dh = np.outer(dz, W2) * (z1 > 0)
            gW1 = X.T @ dh + 2 * l2 * W1
            gb1 = dh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
        else:
            W = params[0]
            z = X @ W
            pred = np.tanh(z)
            dz = 2 * (pred - y) * (1 - pred ** 2) / m
            grads = [X.T @ dz + 2 * l2 * W]
        for i, g in enumerate(grads):
            st[i]["m"] = b1_ * st[i]["m"] + (1 - b1_) * g
            st[i]["v"] = b2_ * st[i]["v"] + (1 - b2_) * g * g
            mhat = st[i]["m"] / (1 - b1_ ** (ep + 1))
            vhat = st[i]["v"] / (1 - b2_ ** (ep + 1))
            params[i] = params[i] - lr * mhat / (np.sqrt(vhat) + 1e-8)

    if arch == "mlp":
        W1, b1, W2, b2v = params[0], params[1], params[2], float(params[3][0])
        return {"arch": "mlp", "feat_names": value_net.FEATURE_NAMES,
                "W": W1.T.tolist(), "b": b1.tolist(), "W2": W2.tolist(), "b2": b2v}
    return {"arch": "linear", "feat_names": value_net.FEATURE_NAMES,
            "W": params[0].tolist(), "b": 0.0}


def eval_model(weights, X, y):
    """Return (mse, sign_accuracy) of a weights dict on (X, y)."""
    model = value_net.ValueModel(weights)
    preds = np.array([model.predict(list(map(float, row))) for row in np.asarray(X)])
    y = np.asarray(y, dtype=np.float64)
    mse = float(np.mean((preds - y) ** 2))
    nz = y != 0
    acc = float(np.mean(np.sign(preds[nz]) == np.sign(y[nz]))) if nz.any() else float("nan")
    return mse, acc


# --------------------------------------------------------------------------- #
# Self-play data collection (needs the engine) — call on Kaggle
# --------------------------------------------------------------------------- #
def collect_selfplay(n_games, agent_fn, to_obs, card_info, deck,
                     battle_start, battle_select, battle_finish, max_steps=4000, seed=0):
    """Play self-play games; return (X, y) of (state features, final outcome)."""
    rng = random.Random(seed)
    X, y = [], []

    def rand_legal(obs):
        sel = obs.get("select")
        if not sel:
            return []
        nopt = len(sel.get("option", []))
        mn = sel.get("minCount", 0) or 0
        return list(range(min(mn, nopt))) if nopt else []

    for g in range(n_games):
        obs, sd = battle_start(deck, deck)
        if obs is None:
            continue
        recorded = []  # (feature_vec, player_to_move)
        result = None
        steps = 0
        try:
            while True:
                cur = obs.get("current")
                if cur is None:
                    break
                if cur.get("result", -1) != -1:
                    result = cur["result"]
                    break
                sel = obs.get("select")
                if sel is None:
                    break
                p = cur.get("yourIndex", 0)
                try:
                    parsed = to_obs(obs).current
                    recorded.append((value_net.extract_features(parsed, p, card_info), p))
                except Exception:
                    pass
                try:
                    choice = agent_fn(obs)
                except Exception:
                    choice = rand_legal(obs)
                obs = battle_select(choice)
                steps += 1
                if steps > max_steps:
                    break
        finally:
            battle_finish()
        if result is None:
            continue
        for feat, p in recorded:
            if result == 2:
                label = 0.0
            else:
                label = 1.0 if result == p else -1.0
            X.append(feat)
            y.append(label)
    return X, y


def main():  # pragma: no cover  (engine-only)
    hits = glob.glob("/kaggle/input/**/cg/api.py", recursive=True)
    assert hits, "cg not found — run on Kaggle with the competition data attached."
    cg_dir = os.path.dirname(os.path.dirname(hits[0]))
    if cg_dir not in sys.path:
        sys.path.insert(0, cg_dir)
    from cg.api import all_card_data, all_attack, to_observation_class
    from cg.game import battle_start, battle_select, battle_finish
    from main import agent  # the FrostWall agent

    card_info = value_net.build_card_info(all_card_data, all_attack)
    deck = [int(x) for x in open("deck.csv").read().split("\n")[:60]]

    print("Collecting self-play data ...")
    X, y = collect_selfplay(40, agent, to_observation_class, card_info, deck,
                            battle_start, battle_select, battle_finish)
    print(f"  collected {len(X)} states")
    n = len(X)
    cut = int(0.85 * n)
    weights = train_value_model(X[:cut], y[:cut], arch="mlp", hidden=16, epochs=500)
    tr = eval_model(weights, X[:cut], y[:cut])
    va = eval_model(weights, X[cut:], y[cut:])
    print(f"  train mse={tr[0]:.3f} acc={tr[1]:.3f} | val mse={va[0]:.3f} acc={va[1]:.3f}")
    with open("value_weights.json", "w") as f:
        json.dump(weights, f)
    print("  wrote value_weights.json — ship it next to main.py to enable the value head.")


if __name__ == "__main__":
    main()

'''

# Set TRAIN=True on Kaggle to self-play, fit the learned value head, and save
# weights. Default False so a normal run stays fast (training adds minutes).
TRAIN = False
if TRAIN:
    exec(TRAINER_SOURCE, globals())   # defines train_value_model / collect_selfplay / eval_model
    set_mode("ismcts")
    card_info = value_net.build_card_info(all_card_data, all_attack)
    Xv, yv = collect_selfplay(30, agent, to_observation_class, card_info, IDS,
                              battle_start, battle_select, battle_finish)
    cut = int(0.85 * len(Xv))
    wv = train_value_model(Xv[:cut], yv[:cut], arch="mlp", hidden=16, epochs=500)
    json.dump(wv, open("value_weights.json", "w"))
    print("collected", len(Xv), "states | val(mse,acc) =", eval_model(wv, Xv[cut:], yv[cut:]))
    globals().update(VALUE_MODEL=value_net.ValueModel(wv), USE_LEARNED_VALUE=True, CARD_INFO=card_info)
    print("Value head enabled for this session; packaging will ship value_weights.json.")
else:
    print("TRAIN=False — skipped. Set TRAIN=True (on Kaggle) to train the value head.")

# %% [notebook cell 18]
# ---- Package the submission ----------------------------------------------
import tarfile, shutil
SUB = "submission_build"
if os.path.exists(SUB):
    shutil.rmtree(SUB)            # clean rebuild so stale files never leak in
os.makedirs(SUB, exist_ok=True)
open(os.path.join(SUB, "deck.csv"), "w").write("\n".join(str(i) for i in IDS) + "\n")
open(os.path.join(SUB, "main.py"), "w").write(MAIN_PY_SOURCE)
open(os.path.join(SUB, "value_net.py"), "w").write(VALUE_NET_SOURCE)
members = ["main.py", "deck.csv", "value_net.py"]
if os.path.exists("value_weights.json"):     # ship the trained value head if it exists
    shutil.copy("value_weights.json", os.path.join(SUB, "value_weights.json"))
    members.append("value_weights.json")
# CRITICAL: bundle the engine package. The ladder runtime does NOT provide `cg`
# on sys.path, so `from cg.api import ...` at the top of main.py raises
# ModuleNotFoundError and the agent never loads. We must ship cg/ inside the
# tarball -- exactly what the official sample_submission does.
shutil.copytree(os.path.join(CG_DIR, "cg"), os.path.join(SUB, "cg"))
members.append("cg")
with tarfile.open("submission.tar.gz", "w:gz") as tf:
    for name in members:
        tf.add(os.path.join(SUB, name), arcname=name)
print("Wrote submission.tar.gz:", members)
with tarfile.open("submission.tar.gz") as tf:
    for m in tf.getmembers(): print("  ", m.name, m.size, "bytes")
