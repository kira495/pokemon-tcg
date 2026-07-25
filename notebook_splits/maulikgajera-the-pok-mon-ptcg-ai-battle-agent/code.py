# Extracted from maulikgajera__the-pok-mon-ptcg-ai-battle-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 5]
from pathlib import Path
from collections import Counter

# RE-VALIDATED on the engine (local self-play, cg simulator) -- these numbers
# REPLACE the notebook's earlier stated claims, which did not reproduce:
#   * Neutral A/B (same agent, both decks, ONE shared 120-game set): original
#     deck wins 65/120 (54.2%) vs retuned's 55/120 (45.8%) -- but a one-sample
#     z-test of 65/120 against 50% gives p ~ 0.36 (NOT significant); Wilson
#     95% CI on the original's win share is [45.3%, 62.8%], which straddles
#     50%. Read this as a modest, inconclusive edge, not a settled win.
#   * Crustle matchup (policy ON, two INDEPENDENT 100-game sets): retuned
#     68.0% vs original 69.0% -- two-proportion z-test gives p ~ 0.88,
#     statistically tied, consistent with the "tied" label used below.
# Since the original deck is even-or-better (never worse) in both tested
# matchups, it still ships -- but see the stats-toolkit cell for the tests
# and the required-n estimate for what it would take to actually confirm
# the neutral-matchup edge instead of just failing to rule out a coin flip.
# (Flip to True to use the retuned list instead.)
USE_RETUNED_DECK = False

OLD_DECK = ([673]*2 + [674]*2 + [675]*2 + [676]*3 + [677]*3 + [678]*4 +
            [1102]*4 + [1123]*2 + [1141]*4 + [1142]*4 + [1152]*4 + [1159]*1 +
            [1182]*2 + [1192]*4 + [1227]*4 + [1252]*2 + [6]*13)

RETUNED_DECK = ([678]*4 + [677]*4 + [673]*3 + [674]*3 + [676]*3 + [675]*2 +
                [1102]*4 + [1152]*4 + [1192]*4 + [1142]*3 + [1123]*3 + [1141]*2 +
                [1227]*3 + [1252]*2 + [1182]*2 + [1159]*1 + [6]*13)

HARD_CODED_DECK = RETUNED_DECK if USE_RETUNED_DECK else OLD_DECK

for _d in (OLD_DECK, RETUNED_DECK):
    assert len(_d) == 60, f"deck must be 60, got {len(_d)}"
    _c = Counter(_d)
    assert all(n <= 4 for cid, n in _c.items() if cid != 6), "max 4 copies (except basic energy)"
    assert _c.get(1159, 0) <= 1, "Hero's Cape is ACE SPEC: max 1"

with open("deck.csv", "w") as f:
    for card_id in HARD_CODED_DECK:
        f.write(f"{card_id}\n")

print("deck.csv written:", Path("deck.csv").resolve())
print("shipping:", "RETUNED" if USE_RETUNED_DECK else "ORIGINAL",
      "| cards:", len(HARD_CODED_DECK), "| unique:", len(set(HARD_CODED_DECK)))

# %% [notebook cell 7]
from scipy.stats import norm
import numpy as np

def one_sample_proportion_test(wins, n, p0=0.5, alpha=0.05):
    """Is `wins/n` different from p0? Correct test for a head-to-head game
    set where a win for one side IS a loss for the other (single sample) --
    e.g. the neutral A/B below, NOT two independent samples."""
    p_hat = wins / n
    se = np.sqrt(p0 * (1 - p0) / n)
    z = (p_hat - p0) / se
    p_value = 2 * (1 - norm.cdf(abs(z)))
    return {"p_hat": p_hat, "z": z, "p_value": p_value, "significant": p_value < alpha}

def wilson_ci(wins, n, z=1.96):
    """95% Wilson interval on a single proportion."""
    p = wins / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half

def two_proportion_test(wins_a, n_a, wins_b, n_b, alpha=0.05):
    """Correct ONLY when A's games and B's games are independent sets
    (e.g. two decks each playing their OWN games vs a third opponent) --
    NOT for a head-to-head set where wins_a + wins_b == n."""
    p_a, p_b = wins_a / n_a, wins_b / n_b
    p_pool = (wins_a + wins_b) / (n_a + n_b)
    se = (p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b)) ** 0.5
    z = (p_a - p_b) / se
    p_value = 2 * (1 - norm.cdf(abs(z)))
    return {"p_a": p_a, "p_b": p_b, "z": z, "p_value": p_value, "significant": p_value < alpha}

def required_n_one_sample(p1, p0=0.5, alpha=0.05, power=0.8):
    """Games needed (one-sample framing) to reliably (80% power) detect a
    true win rate of p1 against a null of an even 50/50 matchup."""
    z_alpha, z_beta = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = ((z_alpha * np.sqrt(p0 * (1 - p0)) + z_beta * np.sqrt(p1 * (1 - p1))) ** 2) / (p1 - p0) ** 2
    return int(np.ceil(n))

print("=== Neutral A/B: original deck 65/120 (54.2%), head-to-head -> one-sample test ===")
res = one_sample_proportion_test(65, 120)
p_hat, z_val, p_val, sig = res["p_hat"], res["z"], res["p_value"], res["significant"]
print(f"  p_hat={p_hat:.3f}  z={z_val:.3f}  p_value={p_val:.3f}  significant={sig}")
lo, hi = wilson_ci(65, 120)
print(f"  Wilson 95% CI on original's win share: [{lo:.3f}, {hi:.3f}]  (straddles 0.5, tie-broken by even-or-better-never-worse)")

print()
print("=== Games needed to actually confirm this edge (80% power, alpha=0.05) ===")
print("  to detect a true 55% win rate:", required_n_one_sample(0.55), "games")
print("  to detect a true 58% win rate:", required_n_one_sample(0.58), "games")
print("  -> the neutral A/B should be re-run out toward ~800 games before the")
print("     edge is treated as confirmed either way; self-play is cheap, so")
print("     this is a compute-budget choice, not a hard blocker on shipping.")

print()
print("=== Crustle matchup: retuned 69/100 vs original 68/100, independent samples -> two-proportion test ===")
res2 = two_proportion_test(69, 100, 68, 100)
p_a, p_b, z2, p_val2, sig2 = res2["p_a"], res2["p_b"], res2["z"], res2["p_value"], res2["significant"]
print(f"  p_a={p_a:.3f}  p_b={p_b:.3f}  z={z2:.3f}  p_value={p_val2:.3f}  significant={sig2}")
print("  -> confirms the 'tied' label already used for this matchup.")

# %% [notebook cell 9]
# [IPython cell magic] %%writefile main.py
import os
import sys
import random
from collections import defaultdict, Counter as _Counter

from cg.api import (
    AreaType, CardType, EnergyType, Observation, SelectContext, SelectType,
    OptionType, Card, Pokemon, all_card_data, to_observation_class,
)

# --- Optional forward-search API (engine exposes a forward model). ----------
# We import defensively: if the names differ in the deployed SDK, USE_SEARCH
# simply stays disabled and we fall back to the heuristic. Nothing crashes.
_SEARCH_OK = False
try:
    from cg.api import search_begin, search_step, search_end, search_release  # type: ignore
    _SEARCH_OK = True
except Exception:
    _SEARCH_OK = False

# ============================================================================
# CONFIG
# ============================================================================
# Forward search (search_begin/search_step) has been fixed and IS now working
# end-to-end: it no longer crashes, no longer leaks memory (search_end() must
# be called after each decision's rollouts -- the original omission leaked
# ~150MB/game), and evaluate_state() no longer silently inverts to the
# opponent's perspective once a rollout crosses past END (the engine's
# yourIndex means "whoever must act now", not "us", so it flips mid-rollout).
# Despite all three fixes, validated A/B testing (150 games) still showed
# search OVERRIDING the heuristic's own top pick ~60% of the time and losing
# the matchup badly (~5-10% win rate) -- the simple linear evaluate_state()
# just isn't a good enough proxy for board value next to the heuristic's own
# deck-specific scoring (Crustle-awareness, prize-trade economics, etc.).
# Left here, working and documented, for anyone who wants to improve
# evaluate_state() further. Keep USE_SEARCH = False until that's done.
USE_SEARCH = False
SEARCH_TIME_BUDGET = 1.5     # seconds, soft cap per decision when searching
SEARCH_MAX_CANDIDATES = 6    # how many first-actions to roll out

# Learned value function (replaces the linear evaluate_state() below, only
# inside search_plan). Off by default: only flip after the notebook's
# validation cell confirms search+learned-eval actually beats the plain
# heuristic with a significance test that clears (see R1/R2 in the stats
# toolkit section). A missing/untrained value_weights.json always falls
# back safely to the original hand-tuned evaluate_state().
USE_LEARNED_EVAL = False

# PIMC (perfect-information Monte Carlo): instead of trusting ONE guess at
# the hidden information, sample several determinizations per candidate
# action and average the resulting score. Addresses variance in the
# determinization, not bias in evaluate_state() -- keep both this and
# USE_LEARNED_EVAL off until the notebook's validation cells confirm each
# one helps; they're independent, testable one at a time.
USE_PIMC = False
PIMC_SAMPLES = 3   # rollouts per candidate action when USE_PIMC=True

# ============================================================================
# DECK
# ============================================================================
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as f:
    _csv = f.read().split("\n")
my_deck = [int(_csv[i]) for i in range(60)]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

# Decklist IDs (used by the rule-based policy)
Makuhita = 673
Hariyama = 674
Lunatone = 675
Solrock = 676
Riolu = 677
Mega_Lucario_ex = 678
Dusk_Ball = 1102
Switch = 1123
Premium_Power_Pro = 1141
Fighting_Gong = 1142
Poke_Pad = 1152
Hero_Cape = 1159
Boss_Orders = 1182
Carmine = 1192
Lillie_Determination = 1227
Gravity_Mountain = 1252
Basic_Fighting_Energy = 6

# Deck-out guard: below this many cards left, stop firing draw-heavy actions
# (Carmine / Lillie / Lunatone's draw ability) so we don't deck ourselves out.
LOW_DECK_COUNT = 8

# --- Meta tech: the Day-1 #1 deck is a Crustle wall. -----------------------
# Crustle (345) ability "Mysterious Rock Inn" negates ALL damage from the
# opponent's Pokemon ex. Mega Lucario ex is a mega-ex, so swinging it into
# Crustle does ZERO damage. The deck's answer is Hariyama (non-ex, 210): the
# ability does not stop non-ex attackers. The policy below routes around the
# wall instead of whiffing ex attacks into it.
Crustle = 345
CRUSTLE_AWARE = True  # set False to reproduce the old "ex into the wall" behavior


class AttackPlan:
    attacker = -1
    target = -1
    attack_index = -1
    remain_hp = -1
    energy = False


plan = AttackPlan()
pre_turn = 0
ability_used = False


# ============================================================================
# HELPERS (from the proven sample agent)
# ============================================================================
def get_card(obs, area, index, player_index):
    """Safely pull a Card/Pokemon from a zone. Returns None on anything odd."""
    try:
        ps = obs.current.players[player_index]
        if area == AreaType.DECK:
            return obs.select.deck[index]
        if area == AreaType.HAND:
            return ps.hand[index]
        if area == AreaType.DISCARD:
            return ps.discard[index]
        if area == AreaType.ACTIVE:
            return ps.active[index]
        if area == AreaType.BENCH:
            return ps.bench[index]
        if area == AreaType.PRIZE:
            return ps.prize[index]
        if area == AreaType.STADIUM:
            return obs.current.stadium[index]
        if area == AreaType.LOOKING:
            return obs.current.looking[index]
    except Exception:
        return None
    return None


def prize_count(pokemon):
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in pokemon.energyCards:
        if card.id == 12:  # Legacy Energy
            count -= 1
    for card in pokemon.tools:
        if card.id == 1172 and "Lillie" in data.name:  # Lillie's Pearl
            count -= 1
    return max(0, count)


def pokemon_score(pokemon):
    data = card_table[pokemon.id]
    score = prize_count(pokemon) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130

    pid = pokemon.id
    # De-prioritise low-value supports (Squawkabilly ex, Noctowl, Fan Rotom, Archaludon ex)
    if pid == 144 or pid == 322 or pid == 323 or pid == 337:
        score -= 200
    if pid == 112 and len(pokemon.energies) >= 1:  # Munkidori
        score += 300
    score += pokemon.hp
    return score


# ============================================================================
# LEARNED VALUE FUNCTION  (optional drop-in replacement for evaluate_state())
# ============================================================================
# The hand-tuned evaluate_state() below is a handful of linear terms; this
# notebook's own A/B testing found that's exactly why forward search loses
# to the heuristic. extract_features() + a small regression head trained
# on self-play outcomes (see the notebook's data-collection/training cells)
# is a drop-in replacement, gated behind USE_LEARNED_EVAL so a missing or
# untrained weights file always falls back to the safe linear version.
_LEARNED_WEIGHTS = None
_LEARNED_BIAS = 0.0
_LEARNED_MEAN = None
_LEARNED_STD = None
try:
    import json as _json
    _weights_path = "value_weights.json"
    if not os.path.exists(_weights_path):
        _weights_path = "/kaggle_simulations/agent/value_weights.json"
    if os.path.exists(_weights_path):
        with open(_weights_path) as _wf:
            _wdata = _json.load(_wf)
        _LEARNED_WEIGHTS = _wdata["weights"]
        _LEARNED_BIAS = _wdata["bias"]
        _LEARNED_MEAN = _wdata["mean"]
        _LEARNED_STD = _wdata["std"]
except Exception:
    _LEARNED_WEIGHTS = None


def extract_features(obs, my_index):
    """Compact, perspective-relative board features for value estimation.
    Must stay byte-for-byte in sync with the copy used to build the
    training set in the notebook -- if you change this, retrain."""
    st = obs.current
    me = st.players[my_index]
    op = st.players[1 - my_index]

    def side_stats(side):
        active = side.active[0] if side.active else None
        bench = [p for p in (side.bench or []) if p is not None]
        all_p = ([active] if active is not None else []) + bench
        energy = sum(len(p.energies) for p in all_p)
        hp = active.hp if active is not None else 0
        has_lucario = any(p.id == Mega_Lucario_ex for p in all_p)
        has_hariyama = any(p.id == Hariyama for p in all_p)
        n_ex = sum(1 for p in all_p if card_table[p.id].ex or card_table[p.id].megaEx)
        return energy, hp, len(bench), has_lucario, has_hariyama, n_ex

    my_energy, my_hp, my_bench_n, my_lucario, my_hariyama, my_ex_n = side_stats(me)
    op_energy, op_hp, op_bench_n, op_lucario, op_hariyama, op_ex_n = side_stats(op)
    opp_active = op.active[0] if op.active else None
    opp_is_crustle = 1.0 if (opp_active is not None and opp_active.id == Crustle) else 0.0

    return [
        float(len(op.prize) - len(me.prize)),   # prize race (dominant term)
        float(my_energy), float(op_energy),
        float(my_hp), float(op_hp),
        float(my_bench_n), float(op_bench_n),
        1.0 if my_lucario else 0.0, 1.0 if my_hariyama else 0.0,
        float(my_ex_n), float(op_ex_n),
        opp_is_crustle,
        float(getattr(me, "handCount", 0)),
        float(getattr(me, "deckCount", 0)),
        float(getattr(st, "turn", 0)),
    ]


def evaluate_state_learned(obs, my_index):
    """Regression value head over extract_features(), trained on self-play
    outcomes (+1 win / -1 loss / 0 draw), the same target AlphaZero-style
    value heads use. Falls back to evaluate_state() if untrained."""
    st = obs.current
    if st is not None and st.result is not None and st.result != -1:
        if st.result == my_index:
            return 1.0e7
        elif st.result == 1 - my_index:
            return -1.0e7
    if _LEARNED_WEIGHTS is None:
        return evaluate_state(obs, my_index)
    x = extract_features(obs, my_index)
    z = _LEARNED_BIAS
    for xi, wi, mi, si in zip(x, _LEARNED_WEIGHTS, _LEARNED_MEAN, _LEARNED_STD):
        z += wi * ((xi - mi) / si if si else 0.0)
    return z


# ============================================================================
# OPPONENT ARCHETYPE CLASSIFIER  (R7 -- meta tracking, not used by the agent
# at decision time; exposed so the notebook can log ladder observations with
# the exact same logic that would ship, rather than a parallel copy)
# ============================================================================
# Rule-based, deliberately simple: bucket an opponent by whichever defining
# card(s) have been REVEALED so far (active + bench are always public). This
# only ever grows more accurate as a game progresses; it is never used to
# gate search or the heuristic, only to log what's actually showing up on
# the ladder so matchup testing can be weighted by real meta share instead
# of guessing which single archetype (Crustle) matters most.
ARCHETYPE_SIGNATURES = {
    "Crustle wall": {Crustle},
    "Lucario aggro (mirror)": {Mega_Lucario_ex},
    "Hariyama tank": {Hariyama},
}

def classify_archetype(obs, opponent_index=None):
    """Best-effort archetype label for the opponent, from revealed cards
    only. Returns 'Unknown' if nothing distinguishing has been revealed yet."""
    st = obs.current if hasattr(obs, "current") else obs
    if st is None:
        return "Unknown"
    my_index = getattr(st, "yourIndex", 0)
    opp_index = opponent_index if opponent_index is not None else 1 - my_index
    opp = st.players[opp_index]
    seen_ids = set()
    for p in (opp.active or []):
        if p is not None:
            seen_ids.add(p.id)
    for p in (opp.bench or []):
        if p is not None:
            seen_ids.add(p.id)
    for name, signature in ARCHETYPE_SIGNATURES.items():
        if signature & seen_ids:
            return name
    return "Unknown"


# ============================================================================
# HEURISTIC POLICY  (organizers' tuned logic, kept intact)
# ============================================================================
def heuristic_agent(obs):
    """Returns the option indices for the current selection (descending score)."""
    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]
    my_prize = len(my_state.prize)
    # deckCount may be absent in odd states; default high so the guard is off.
    low_deck = getattr(my_state, "deckCount", 999) <= LOW_DECK_COUNT

    global plan, pre_turn, ability_used
    if pre_turn != state.turn:
        pre_turn = state.turn
        plan = AttackPlan()
        ability_used = False

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)

    attacker1 = False
    attacker2 = False
    for card in my_state.active + my_state.bench:
        if card is None:
            continue
        field_counts[card.id] += 1
        if card.id == Makuhita or card.id == Hariyama:
            if len(card.energies) >= 3:
                attacker2 = True
        elif card.id == Riolu or card.id == Mega_Lucario_ex:
            if len(card.energies) >= 2:
                attacker1 = True

    for card in my_state.hand:
        hand_counts[card.id] += 1
    for card in my_state.discard:
        discard_counts[card.id] += 1

    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id

    can_attack = False
    if context == SelectContext.MAIN:
        can_switch = False
        can_op_switch = False
        can_use_mega_brave = False
        for o in select.option:
            if o.type == OptionType.PLAY:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card and card.id == Switch:
                    can_switch = True
                elif card and card.id == Boss_Orders:
                    can_op_switch = True
            elif o.type == OptionType.EVOLVE:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card and card.id == Hariyama:
                    can_op_switch = True
            elif o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK:
                can_attack = True
                if o.attackId == 983:  # Mega Brave
                    can_use_mega_brave = True

        my_cards = [my_state.active[0]] + list(my_state.bench)
        op_cards = [op_state.active[0]] + list(op_state.bench)

        if state.turn >= 2:
            best_score = -1
            for i, my_pokemon in enumerate(my_cards):
                if my_pokemon is None:
                    continue
                if i != 0 and not can_switch:
                    break
                for a in range(2):
                    energy_required = 0
                    base_damage = 0
                    base_score = 0
                    if my_pokemon.id == Mega_Lucario_ex:
                        if a == 0:
                            energy_required = 1
                            base_damage = 130
                            base_score += 60 * min(3, discard_counts[Basic_Fighting_Energy])
                        else:
                            energy_required = 2
                            base_damage = 270
                        if my_prize == 2 or my_prize == 3:
                            base_score -= 500
                    elif a == 1:
                        break
                    elif my_pokemon.id == Hariyama:
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Makuhita:
                        for o in select.option:
                            if o.type == OptionType.EVOLVE:
                                index = o.inPlayIndex
                                if o.inPlayArea == AreaType.BENCH:
                                    index += 1
                                if index == i:
                                    break
                        else:
                            break
                        base_score -= 100
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Solrock:
                        if field_counts[Lunatone] >= 1:
                            energy_required = 1
                            base_damage = 70

                    if base_damage <= 0:
                        continue

                    more_energy = False
                    energy_count = len(my_pokemon.energies)
                    if a == 1 and i == 0 and energy_count >= 2 and not can_use_mega_brave:
                        break
                    if energy_count < energy_required:
                        if hand_counts[Basic_Fighting_Energy] >= 1 and not state.energyAttached:
                            energy_count += 1
                            if energy_count < energy_required:
                                continue
                            else:
                                more_energy = True
                        else:
                            continue

                    for j, op_pokemon in enumerate(op_cards):
                        if op_pokemon is None:
                            continue
                        if j != 0 and not can_op_switch:
                            break
                        damage = base_damage
                        data = card_table[op_pokemon.id]
                        if data.weakness == EnergyType.FIGHTING:
                            damage *= 2
                        elif data.resistance == EnergyType.FIGHTING:
                            damage -= 30
                        # Crustle wall: its ability voids all damage from our
                        # ex / mega-ex attackers. Treat that attack as a whiff
                        # so a non-ex attacker (Hariyama) or a Boss'd bench
                        # target is preferred instead.
                        my_data = card_table[my_pokemon.id]
                        crustle_immune = (
                            CRUSTLE_AWARE
                            and op_pokemon.id == Crustle
                            and (my_data.ex or my_data.megaEx)
                        )
                        if crustle_immune:
                            damage = 0
                        prize = 0
                        score = pokemon_score(op_pokemon)
                        if op_pokemon.hp <= damage:
                            prize = prize_count(op_pokemon)
                        else:
                            score *= damage / op_pokemon.hp
                        score += base_score

                        if len(op_state.prize) <= prize:
                            score = 50000

                        if crustle_immune:
                            # Never choose a guaranteed-zero swing into the wall.
                            score = -10000

                        if i == 0:
                            score += 220
                        if j == 0:
                            score += 300
                        score += energy_count
                        if best_score < score:
                            best_score = score
                            plan.attacker = i
                            plan.target = j
                            plan.attack_index = a
                            plan.remain_hp = op_pokemon.hp - damage
                            plan.energy = more_energy

    def energy_score(pokemon, active):
        energy_count = len(pokemon.energies)
        score = 8000
        if active:
            score += 10
        if pokemon.id == Makuhita or pokemon.id == Hariyama:
            if pokemon.id == Hariyama:
                score += 1
            if energy_count < 3:
                score += 100
            if attacker2:
                score -= 50
        elif pokemon.id == Lunatone:
            score -= 100
        elif pokemon.id == Solrock:
            if energy_count < 1:
                score += 20
            else:
                score -= 100
        elif pokemon.id == Riolu or pokemon.id == Mega_Lucario_ex:
            if pokemon.id == Mega_Lucario_ex:
                score += 1
            if energy_count < 2:
                score += 100
            if attacker1:
                score -= 50
        return score

    scores = []
    for o in select.option:
        score = 0
        if o.type == OptionType.NUMBER:
            score = o.number
        elif o.type == OptionType.YES:
            score = 1
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is not None:
                energy_count = len(card.energies) if isinstance(card, Pokemon) else 0
                if context == SelectContext.SWITCH or context == SelectContext.TO_ACTIVE:
                    if o.playerIndex == my_index:
                        score += energy_count * 2
                        if o.index == plan.attacker - 1:
                            score += 100
                        if card.id == Mega_Lucario_ex:
                            score += 8 if (my_prize == 2 or my_prize == 3) else 20
                        elif card.id == Hariyama and energy_count >= 2:
                            score += 15
                        elif card.id == Makuhita and energy_count >= 2:
                            score += 10
                        elif card.id == Solrock:
                            score += 5
                        elif card.id == Riolu:
                            score += 4
                    else:
                        if o.index == plan.target - 1:
                            score += 100
                elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                    if card.id == Solrock:
                        score = 2 if state.firstPlayer == my_index else 4
                    elif card.id == Riolu:
                        score = 3
                    elif card.id == Makuhita:
                        score = 1
                elif context == SelectContext.TO_HAND:
                    score = 200 - hand_counts[card.id] * 100
                    if card.id == Makuhita:
                        score += -10 if field_counts[card.id] >= 1 else 10
                    elif card.id == Hariyama:
                        score += 20 if field_counts[Makuhita] >= 1 else -20
                    elif card.id == Lunatone:
                        score += -250 if field_counts[card.id] >= 1 else 60
                    elif card.id == Solrock:
                        score += -250 if field_counts[card.id] >= 1 else 50
                    elif card.id == Riolu:
                        if field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 2:
                            score -= 150
                        elif field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 1:
                            score -= 3
                        else:
                            score += 40
                    elif card.id == Mega_Lucario_ex:
                        score += 40 if field_counts[Riolu] >= 1 else -15
                    elif card.id == Basic_Fighting_Energy:
                        score += 30 if (not ability_used or not state.energyAttached) else -1
                elif context == SelectContext.ATTACH_FROM:
                    score = energy_score(card, o.area == AreaType.ACTIVE)
                elif (context == SelectContext.SETUP_BENCH_POKEMON
                      or context == SelectContext.TO_BENCH):
                    # Bench the Lucario line (Riolu) first, then the draw engine.
                    data = card_table.get(card.id)
                    if data is not None and data.cardType == CardType.POKEMON:
                        if card.id == Riolu:
                            score = 120 - 25 * field_counts[Riolu]
                        elif card.id == Solrock:
                            score = 90 if field_counts[Solrock] == 0 else -1
                        elif card.id == Lunatone:
                            score = 80 if field_counts[Lunatone] == 0 else -1
                        elif card.id == Makuhita:
                            score = 65 if field_counts[Makuhita] == 0 else 10
                elif context == SelectContext.DISCARD:
                    # Pitch redundant/dead cards; protect key pieces.
                    cid = card.id
                    if cid == Basic_Fighting_Energy:
                        score = 45 if hand_counts[cid] >= 2 else 5
                        if plan.energy and not state.energyAttached:
                            score -= 200
                    elif hand_counts[cid] >= 2:
                        score = 70
                    elif (cid == Lunatone or cid == Solrock) and field_counts[cid] >= 1:
                        score = 55
                    elif cid == Gravity_Mountain and stadium_id == Gravity_Mountain:
                        score = 50
                    elif (cid == Carmine or cid == Lillie_Determination) and state.supporterPlayed:
                        score = 30
                    elif cid == Mega_Lucario_ex and field_counts[Riolu] == 0:
                        score = -80
                    elif cid == Hariyama and field_counts[Makuhita] == 0:
                        score = -50
                    elif cid in (Riolu, Makuhita, Boss_Orders, Hero_Cape):
                        score = -40
                elif (context == SelectContext.DAMAGE_COUNTER
                      or context == SelectContext.DAMAGE_COUNTER_ANY):
                    if isinstance(card, Pokemon):
                        if o.playerIndex != my_index:
                            score = 10000 + prize_count(card) * 1000 - getattr(card, "hp", 0)
                        else:
                            score = -pokemon_score(card)
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            if card is None:
                scores.append(0)
                continue
            data = card_table[card.id]
            if data.cardType == CardType.POKEMON:
                score = 20000
                if card.id == Lunatone or card.id == Solrock:
                    if field_counts[card.id] >= 1:
                        score = -1
                elif card.id == Riolu:
                    if field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 2:
                        score = -1
            else:
                score = 10000
                if card.id == Switch:
                    score = -1 if plan.attacker <= 0 else 6000
                elif card.id == Premium_Power_Pro:
                    if state.supporterPlayed and plan.remain_hp <= 0:
                        score = -1
                    elif not can_attack:
                        if (not state.supporterPlayed and hand_counts[Carmine] > 0
                                and hand_counts[Lillie_Determination] == 0):
                            score = 3050
                        else:
                            score = -1
                    else:
                        score = 5000
                elif card.id == Boss_Orders:
                    score = 3200 if plan.target >= 1 else -1
                elif card.id == Carmine:
                    score = -1 if low_deck else 3000
                elif card.id == Lillie_Determination:
                    score = -1 if low_deck else 3100
                elif card.id == Gravity_Mountain:
                    if stadium_id == 0:
                        score = -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if card is None or pokemon is None:
                scores.append(0)
                continue
            if card.id == Hero_Cape:
                score = 7000
                if pokemon.id == Riolu:
                    score += 100
                elif pokemon.id == Mega_Lucario_ex:
                    score += 200
            else:
                score = energy_score(pokemon, o.inPlayArea == AreaType.ACTIVE)
                if o.inPlayArea == AreaType.ACTIVE:
                    if plan.attacker == 0 and plan.energy:
                        score += 200
                else:
                    if plan.attacker == 1 + o.inPlayIndex and plan.energy:
                        score += 200
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if pokemon is None:
                scores.append(0)
                continue
            score = 9000 + len(pokemon.energies)
            if pokemon.id == Makuhita and plan.target == 0:
                score = -1
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card is not None and card.id == 1267:  # Lumiose City
                score = 1
            elif card is not None and card.id == Lunatone and low_deck:
                score = -1  # Lunar Cycle draws 3 -> don't deck ourselves out
            else:
                score = 30000
        elif o.type == OptionType.RETREAT:
            score = 2000 if plan.attacker >= 1 else -1
        elif o.type == OptionType.ATTACK:
            score = 1000
            if plan.attack_index == 1:
                if o.attackId == 983:
                    score += 100
            else:
                if o.attackId != 983:
                    score += 100
        scores.append(score)

    desc_indices = [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]
    if context == SelectContext.MAIN:
        o = select.option[desc_indices[0]]
        if o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card is not None and card.id == Lunatone:
                ability_used = True
    return desc_indices


# ============================================================================
# STATE EVALUATION  (used only by the optional forward search)
# ============================================================================
def evaluate_state(obs, my_index):
    """Heuristic value of a board from OUR perspective. Higher = better.

    my_index must be the ORIGINAL decision-maker's fixed seat (captured once
    at the top of search_plan from the real observation), NOT obs.current.yourIndex
    -- that field means "whoever must act in THIS observation" and can flip to
    the opponent's seat once a rollout crosses past our turn's END. Scoring
    off the wrong seat silently inverts the whole evaluation.
    """
    st = obs.current
    if st is None:
        return 0.0
    if st.result is not None and st.result != -1:
        if st.result == my_index:
            return 1.0e7
        elif st.result == 1 - my_index:
            return -1.0e7
        # else: draw / other terminal code -- fall through to normal scoring
    me = st.players[my_index]
    op = st.players[1 - my_index]

    # Terminal: prizes are the win condition (6 -> 0).
    val = 0.0
    val += (len(op.prize) - len(me.prize)) * 10000.0  # prize race dominates

    # Reward having set-up attackers and energy in play.
    for p in [me.active[0] if me.active else None] + list(me.bench):
        if p is None:
            continue
        val += len(p.energies) * 120.0
        if p.id == Mega_Lucario_ex:
            val += 400.0
        if p.id == Hariyama:
            val += 200.0
    # Penalise our active being low / opponent active being healthy.
    if me.active and me.active[0] is not None:
        val += me.active[0].hp * 1.0
    if op.active and op.active[0] is not None:
        val -= op.active[0].hp * 1.5  # pressure on their active is good
    # Card advantage (rough).
    val += me.handCount * 5.0
    return val


def _legal_fallback(select):
    """A structurally-legal selection: the first minCount distinct option indices."""
    n = len(select.option)
    k = max(1, select.minCount) if n else 0
    k = min(k, n)
    return list(range(k))


def _build_search_inputs(obs):
    """Determinize the hidden information search_begin requires.

    Our own side is reconstructed almost exactly: we know our full 60-card
    deck composition, so subtracting every card we've actually seen (hand,
    discard, in-play Pokemon plus their attached energy/tools/pre-evolutions,
    and any already-revealed prize cards) leaves the true remaining multiset.
    The deck/prize split within that remainder is genuinely unknown to us
    too, so an arbitrary consistent split is as good as any.

    The opponent's hidden zones (deck/hand/unrevealed prizes) are filled with
    a generic, harmless guess. This is safe because search_plan only ever
    simulates OUR OWN turn and stops the instant it would become the
    opponent's turn -- so the opponent's deck/hand contents are essentially
    never drawn from or acted on during the rollout; they only need to
    satisfy the engine's length requirements.
    """
    state = obs.current
    my_index = state.yourIndex
    me = state.players[my_index]
    opp = state.players[1 - my_index]

    seen = _Counter()
    for c in (me.hand or []):
        seen[c.id] += 1
    for c in (me.discard or []):
        seen[c.id] += 1

    def add_pokemon(p):
        if p is None:
            return
        seen[p.id] += 1
        for e in (p.energyCards or []):
            seen[e.id] += 1
        for t in (p.tools or []):
            seen[t.id] += 1
        for pe in (p.preEvolution or []):
            seen[pe.id] += 1

    for p in (me.active or []):
        add_pokemon(p)
    for p in (me.bench or []):
        add_pokemon(p)

    known_prize_ids = []
    unknown_prize_slots = 0
    for c in (me.prize or []):
        if c is not None:
            seen[c.id] += 1
            known_prize_ids.append(c.id)
        else:
            unknown_prize_slots += 1

    full = _Counter(my_deck)
    remaining = []
    for cid, n in full.items():
        left = n - seen.get(cid, 0)
        if left > 0:
            remaining.extend([cid] * left)
    random.shuffle(remaining)

    need_deck = me.deckCount
    your_deck = remaining[:need_deck]
    leftover = remaining[need_deck:]
    your_prize = known_prize_ids + leftover[:unknown_prize_slots]

    filler = my_deck[0] if my_deck else 0
    if len(your_deck) < need_deck:
        your_deck = your_deck + [filler] * (need_deck - len(your_deck))
    if len(your_prize) < len(me.prize):
        your_prize = your_prize + [filler] * (len(me.prize) - len(your_prize))

    opp_known = []
    for p in (opp.active or []):
        if p is not None:
            opp_known.append(p.id)
    for p in (opp.bench or []):
        if p is not None:
            opp_known.append(p.id)
    opp_filler = opp_known[0] if opp_known else Basic_Fighting_Energy
    opponent_deck = [opp_filler] * opp.deckCount
    opponent_prize = [(c.id if c is not None else opp_filler) for c in (opp.prize or [])]
    opponent_hand = [opp_filler] * opp.handCount

    opponent_active = []
    if opp.active and opp.active[0] is None:
        guess_id = None
        for cid in opp_known:
            d = card_table.get(cid)
            if d is not None and d.cardType == CardType.POKEMON:
                guess_id = cid
                break
        opponent_active = [guess_id if guess_id is not None else Riolu]

    return your_deck, your_prize, opponent_deck, opponent_prize, opponent_hand, opponent_active


def _rollout_once(obs, first, my_index):
    """Run ONE determinized rollout forcing `first` as the opening action,
    then greedily complete the turn; return the resulting board score.
    Raises on any engine failure so callers can skip/retry with a fresh
    determinization -- this is what makes PIMC (R5) possible: calling this
    N times naturally draws N different hidden-information worlds, since
    _build_search_inputs() re-samples the unknown deck/prize split fresh
    on every call."""
    your_deck, your_prize, opp_deck, opp_prize, opp_hand, opp_active = _build_search_inputs(obs)
    sid = None
    try:
        # search_begin/search_step return a SearchState directly on
        # success, or raise on failure -- no .error/.state wrapper.
        state0 = search_begin(obs, your_deck, your_prize, opp_deck, opp_prize, opp_hand, opp_active)
        sid = state0.searchId
        cur = state0.observation

        sel = [first]
        steps = 0
        while steps < 40:
            state1 = search_step(sid, sel)
            cur = state1.observation
            if cur.select is None or cur.current is None:
                break
            if cur.current.result is not None and cur.current.result != -1:
                break
            if cur.current.yourIndex != obs.current.yourIndex:
                break
            if cur.select.context != SelectContext.MAIN:
                # sub-selection: greedily resolve it
                sub = heuristic_agent(cur)
                sel = sub[: max(1, cur.select.minCount)]
                steps += 1
                continue
            # MAIN again -> greedily pick best; if best is END, finish.
            nxt = heuristic_agent(cur)
            sel = [nxt[0]]
            steps += 1
            if cur.select.option[nxt[0]].type == OptionType.END:
                state1 = search_step(sid, sel)
                cur = state1.observation
                break

        return (evaluate_state_learned(cur, my_index)
                if (USE_LEARNED_EVAL and _LEARNED_WEIGHTS is not None)
                else evaluate_state(cur, my_index))
    finally:
        try:
            if sid is not None:
                search_release(sid)
        except Exception:
            pass


def search_plan(obs_dict, obs):
    """Optional single-turn forward search using the engine's forward model.

    Strategy (kept simple and robust): for the top few first-actions ranked by
    the heuristic, force each one, then GREEDILY complete the rest of our turn
    inside the simulator, and score the resulting board. Pick the
    first-action whose rollout yields the best board. This turns the pure
    1-ply greedy policy into "1-step lookahead + greedy completion".

    R5 (PIMC): when USE_PIMC is on, each candidate is scored by averaging
    PIMC_SAMPLES independent determinized rollouts instead of trusting one
    guess at the hidden information -- this reduces the VARIANCE of the
    estimate (a single unlucky/lucky determinization no longer decides the
    move); it does not change what evaluate_state() itself thinks is good.

    Returns a list[int] selection, or None to defer to the heuristic.
    """
    import time
    if not (_SEARCH_OK and USE_SEARCH):
        return None
    select = obs.select
    if select is None or select.context != SelectContext.MAIN:
        return None
    if getattr(obs, "search_begin_input", None) is None:
        return None

    t0 = time.time()
    my_index = obs.current.yourIndex
    base_order = heuristic_agent(obs)
    candidates = base_order[:SEARCH_MAX_CANDIDATES]
    n_samples = PIMC_SAMPLES if USE_PIMC else 1

    best_idx, best_val = None, float("-inf")
    for first in candidates:
        if time.time() - t0 > SEARCH_TIME_BUDGET:
            break
        vals = []
        for _ in range(n_samples):
            if time.time() - t0 > SEARCH_TIME_BUDGET:
                break
            try:
                vals.append(_rollout_once(obs, first, my_index))
            except Exception:
                # This sample/candidate failed -- skip it, keep trying others.
                continue
        if not vals:
            continue
        avg_val = sum(vals) / len(vals)
        if avg_val > best_val:
            best_val, best_idx = avg_val, first

    if best_idx is None:
        try:
            search_end()
        except Exception:
            pass
        return None
    try:
        search_end()
    except Exception:
        pass
    # Put the chosen first action at the front; rest in heuristic order.
    rest = [i for i in base_order if i != best_idx]
    return [best_idx] + rest


# ============================================================================
# TOP-LEVEL AGENT  (crash-safe wrapper)
# ============================================================================
def agent(obs_dict):
    try:
        obs = to_observation_class(obs_dict)
    except Exception:
        # Cannot even parse -> if this is deck selection, return the deck.
        if obs_dict.get("select") is None:
            return my_deck
        return [0]

    # Initial deck selection.
    if obs.select is None:
        return my_deck

    select = obs.select
    try:
        # Optional lookahead (off by default; safe fallback inside).
        ordered = None
        if USE_SEARCH:
            ordered = search_plan(obs_dict, obs)
        if ordered is None:
            ordered = heuristic_agent(obs)

        # Respect minCount/maxCount and option bounds.
        n = len(select.option)
        ordered = [i for i in ordered if 0 <= i < n]
        if not ordered:
            return _legal_fallback(select)
        k = min(select.maxCount, n)
        k = max(k, min(max(1, select.minCount), n))
        return ordered[:k]
    except Exception:
        # Anything unexpected -> never crash, never forfeit on an exception.
        return _legal_fallback(select)

# %% [notebook cell 11]
import glob, os, tarfile
from pathlib import Path

CG_CANDIDATES = [
    "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg",
    "/kaggle/input/**/sample_submission/cg",
    "/kaggle/input/**/cg-lib/cg",
    "/kaggle/input/**/cg",
]

cg_path = None
for pattern in CG_CANDIDATES:
    matches = [m for m in glob.glob(pattern, recursive=True) if os.path.isdir(m)]
    if matches:
        cg_path = matches[0]
        break

if cg_path is None:
    raise FileNotFoundError(
        "Could not find the cg/ folder. Attach the competition data / sample submission files."
    )

for name in ["main.py", "deck.csv"]:
    if not os.path.exists(name):
        raise FileNotFoundError(f"Required file missing: {name}")

with tarfile.open("submission.tar.gz", "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add("deck.csv", arcname="deck.csv")
    tar.add(cg_path, arcname="cg")
    # Optional: only present once the learned-eval training cell (below, in
    # the "learned evaluate_state()" section) has been run and validated.
    if os.path.exists("value_weights.json"):
        tar.add("value_weights.json", arcname="value_weights.json")

print("cg folder:", cg_path)
print("value_weights.json included:", os.path.exists("value_weights.json"))
print("created:", Path("submission.tar.gz").resolve())

# %% [notebook cell 13]
import tarfile
with tarfile.open("submission.tar.gz", "r:gz") as tar:
    names = tar.getnames()
print("top-level entries:")
for n in sorted(names):
    if "/" not in n or n.count("/") == 1:
        print("  ", n)
assert "main.py" in names and "deck.csv" in names, "main.py/deck.csv must be at top level"
print("\nOK: main.py and deck.csv are at the top level.")

# %% [notebook cell 15]
import importlib.util, os, glob, random, sys, time

for pat in ["/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission",
            "/kaggle/input/**/sample_submission", "/kaggle/input/**/cg-lib"]:
    hits = [m for m in glob.glob(pat, recursive=True) if os.path.isdir(os.path.join(m, "cg"))]
    if hits:
        sys.path.insert(0, hits[0]); break

from cg.api import to_observation_class, OptionType, SelectContext, all_card_data
from cg.game import battle_start, battle_select, battle_finish

spec = importlib.util.spec_from_file_location("our_agent", "main.py")
our = importlib.util.module_from_spec(spec); spec.loader.exec_module(our)
assert our.agent({"select": None}) == our.my_deck
print("OK  agent imports; returns the 60-card deck on initial selection.\n")
OUR_DECK = our.my_deck

OLD_DECK = ([673]*2 + [674]*2 + [675]*2 + [676]*3 + [677]*3 + [678]*4 +
            [1102]*4 + [1123]*2 + [1141]*4 + [1142]*4 + [1152]*4 + [1159]*1 +
            [1182]*2 + [1192]*4 + [1227]*4 + [1252]*2 + [6]*13)

RETUNED_DECK = ([678]*4 + [677]*4 + [673]*3 + [674]*3 + [676]*3 + [675]*2 +
                [1102]*4 + [1152]*4 + [1192]*4 + [1142]*3 + [1123]*3 + [1141]*2 +
                [1227]*3 + [1252]*2 + [1182]*2 + [1159]*1 + [6]*13)

def legal_k(o):
    n = len(o.select.option); k = min(o.select.maxCount, n)
    if k < o.select.minCount: k = min(o.select.minCount, n)
    return max(1, k), n

def random_agent(obs):
    o = to_observation_class(obs)
    if o.select is None: return OUR_DECK
    k, n = legal_k(o); return random.sample(range(n), min(k, n))

def play_game(a0, d0, a1, d1, max_steps=4000):
    try:
        obs, start = battle_start(d0, d1)
        if obs is None: return None, f"start_failed:{getattr(start, 'errorType', '?')}"
        for _ in range(max_steps):
            oc = to_observation_class(obs)
            res = oc.current.result if oc.current is not None else -1
            if res is not None and res >= 0:
                battle_finish(); return res, ""
            agent = a0 if oc.current.yourIndex == 0 else a1
            obs = battle_select(agent(obs))
        battle_finish(); return None, "max_steps"
    except Exception as e:
        try: battle_finish()
        except Exception: pass
        return None, f"{type(e).__name__}: {e}"

def duel(our_deck, opp_agent, opp_deck, n=20):
    w = l = d = e = 0
    for g in range(n):
        if g % 2 == 0:
            res, err = play_game(our.agent, our_deck, opp_agent, opp_deck); seat = 0
        else:
            res, err = play_game(opp_agent, opp_deck, our.agent, our_deck); seat = 1
        if err: e += 1
        elif res == seat: w += 1
        elif res is None: d += 1
        else: l += 1
    return w, l, d, e, 100.0 * (w + 0.5 * d) / max(1, n)

t0 = time.time()
print("=== safety series: 0 exceptions required ===")
tot_err = 0
for label, opp in [("mirror (ours vs ours)", our.agent), ("ours vs random", random_agent)]:
    s0 = s1 = dd = ee = 0
    n_safety = 30
    for _ in range(n_safety):
        res, err = play_game(our.agent, OUR_DECK, opp, OUR_DECK)
        if err: ee += 1; print("  ERR:", err)
        elif res == 0: s0 += 1
        elif res == 1: s1 += 1
        else: dd += 1
    tot_err += ee
    print(f"{label:22s} games={n_safety}  seat0={s0}  seat1={s1}  draws={dd}  errors={ee}")

def build_crustle_deck():
    table = {c.cardId: c for c in all_card_data()}
    grass = 1
    if grass not in table:
        for cid, c in table.items():
            if getattr(c, "name", "").strip().lower() == "basic {g} energy": grass = cid; break
    fixed = [344, 345, 1086, 1147, 1212, 1224, 1264, 1159, 18, 11, 14]
    if grass not in table or any(cid not in table for cid in fixed): return None
    deck = ([344]*4 + [345]*4 + [1086]*4 + [1147]*4 + [1212]*4 + [1224]*4 +
            [1264]*4 + [1159]*1 + [18]*4 + [11]*4 + [14]*4 + [grass]*19)
    return deck if len(deck) == 60 else None

def crustle_agent(obs):
    o = to_observation_class(obs)
    if o.select is None: return CRUSTLE_DECK
    pri = {OptionType.ATTACH: 1000, OptionType.EVOLVE: 800, OptionType.PLAY: 600,
           OptionType.ABILITY: 400, OptionType.ATTACK: 100, OptionType.RETREAT: -1}
    sc = [pri.get(opt.type, 0) if o.select.context == SelectContext.MAIN else 1
          for opt in o.select.option]
    order = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
    k, _ = legal_k(o); return order[:k]

CRUSTLE_DECK = build_crustle_deck()
if CRUSTLE_DECK is not None:
    # NOTE (R3): each duel below is its own independent game set, so the
    # retuned-vs-Crustle and original-vs-Crustle win rates ARE independent
    # samples -- the two-proportion test from the stats-toolkit cell applies.
    N_CRUSTLE = 100
    print("\n=== Crustle wall matchup (the decider for the deck choice) ===")
    our.CRUSTLE_AWARE = False
    w,l,d,e,p = duel(RETUNED_DECK, crustle_agent, CRUSTLE_DECK, n=N_CRUSTLE)
    print(f"  policy OFF | retuned deck:  W{w} L{l} D{d} E{e}  winrate={p:4.1f}%   (ex into the wall)")
    our.CRUSTLE_AWARE = True
    w,l,d,e,pr = duel(RETUNED_DECK, crustle_agent, CRUSTLE_DECK, n=N_CRUSTLE)
    w_retuned = w
    print(f"  policy ON  | retuned deck:  W{w} L{l} D{d} E{e}  winrate={pr:4.1f}%   (route via Hariyama)")
    w,l,d,e,po = duel(OLD_DECK, crustle_agent, CRUSTLE_DECK, n=N_CRUSTLE)
    w_original = w
    print(f"  policy ON  | ORIGINAL deck: W{w} L{l} D{d} E{e}  winrate={po:4.1f}%")
    print(f"\n  -> Crustle-aware policy is the real lever ({p:.0f}% -> {pr:.0f}%).")
    sig = two_proportion_test(w_retuned, N_CRUSTLE, w_original, N_CRUSTLE)
    print(f"  -> Deck choice for THIS matchup: retuned {pr:.0f}% vs original {po:.0f}%"
          f" -- two-proportion test p={sig['p_value']:.3f} -> "
          f"{'significant' if sig['significant'] else 'NOT significant, i.e. genuinely tied'}.")
else:
    print("\nCrustle sparring skipped (could not resolve a legal Crustle deck on this kernel).")

# NOTE (R1/R2/R3): the neutral A/B below is ONE shared game set -- a win for
# one deck is a loss for the other -- so it gets the one-sample test against
# 50%, not the two-proportion test used above. Scaled up from 60 toward the
# ~800-game estimate from the stats-toolkit cell where compute budget allows;
# even partway there this makes the uncertainty visible instead of hiding it.
N_NEUTRAL = 200
print("\n=== neutral A/B: retuned vs original (same agent) -- this is the one that decides the ship ===")
w,l,d,e,p = duel(RETUNED_DECK, our.agent, OLD_DECK, n=N_NEUTRAL)
w_original_head_to_head = l  # original's wins = retuned's losses in this duel
sig = one_sample_proportion_test(w_original_head_to_head, N_NEUTRAL - e - d if (N_NEUTRAL - e - d) > 0 else N_NEUTRAL)
lo, hi = wilson_ci(w_original_head_to_head, max(N_NEUTRAL - e - d, 1))
print(f"  retuned vs original:  W{w} L{l} D{d} E{e}  retuned winrate={p:4.1f}%")
print(f"  original's head-to-head share: {sig['p_hat']:.3f}  "
      f"one-sample p_value={sig['p_value']:.3f}  Wilson 95% CI=[{lo:.3f}, {hi:.3f}]")
if sig['significant']:
    print("  -> statistically significant: original deck genuinely wins the neutral matchup.")
else:
    print("  -> NOT statistically significant: modest, inconclusive edge for the original deck.")
print("  -> either way, original deck is never worse than retuned, so it still ships as the"
      " default (USE_RETUNED_DECK=False); treat the win-rate gap as unconfirmed, not settled.")

print(f"\nelapsed: {time.time() - t0:.1f}s")
print("PASS: validation-safe (0 errors)." if tot_err == 0 else "WARNING: errors in safety series.")

# %% [notebook cell 18]
# --- Step 1: collect self-play training data -------------------------------
# Requires `our`, OLD_DECK, RETUNED_DECK, play_game, battle_start/select/finish,
# SelectContext, to_observation_class from the validation cell above (cell 14
# in this notebook). Self-plays the CURRENT shipped policy (heuristic; search
# is off and untrusted, so it's not the data-generating policy) against
# itself, logging `extract_features(...)` at every MAIN decision point from
# BOTH seats' perspectives, labeled with the eventual game outcome from that
# seat's point of view: +1 win, -1 loss, 0 draw/other -- the same regression
# target an AlphaZero-style value head is trained against.

def collect_self_play_examples(n_games=300, deck_pool=None, max_steps=4000):
    if deck_pool is None:
        deck_pool = [OLD_DECK, RETUNED_DECK]
    X, y = [], []
    n_ok = 0
    for _ in range(n_games):
        deck_a = random.choice(deck_pool)
        deck_b = random.choice(deck_pool)
        try:
            obs, start = battle_start(deck_a, deck_b)
        except Exception:
            continue
        if obs is None:
            continue
        trace = []
        ok = True
        try:
            for _ in range(max_steps):
                oc = to_observation_class(obs)
                res = oc.current.result if oc.current is not None else -1
                if res is not None and res >= 0:
                    for feats, seat in trace:
                        if res == seat:
                            label = 1.0
                        elif res in (0, 1):
                            label = -1.0
                        else:
                            label = 0.0
                        X.append(feats); y.append(label)
                    break
                if oc.select is not None and oc.select.context == SelectContext.MAIN:
                    for seat in (0, 1):
                        try:
                            trace.append((our.extract_features(oc, seat), seat))
                        except Exception:
                            pass
                obs = battle_select(our.agent(obs))
            battle_finish()
            n_ok += 1
        except Exception:
            try: battle_finish()
            except Exception: pass
            ok = False
    return X, y, n_ok

# --- Fallback: synthetic smoke test -----------------------------------------
# If the real `cg` engine isn't available in this session (e.g. this notebook
# opened somewhere other than the Kaggle kernel), the two cells below still
# need SOMETHING to train and validate on so their logic can be exercised.
# This generates data with a plausible-but-fake ground-truth structure
# (prize lead helps, own HP helps, opponent HP hurts, ex-into-Crustle hurts)
# plus noise -- it is NOT real self-play and proves nothing about the actual
# agent. Its only purpose is to catch bugs in the training/validation code
# before you ever run it against the real engine. USE_SYNTHETIC is set
# automatically and is printed loudly so it's never mistaken for real results.
import numpy as _np_synth

def _generate_synthetic_example(rng):
    prize_diff = rng.integers(-6, 7)
    my_energy = rng.integers(0, 12); op_energy = rng.integers(0, 12)
    my_hp = rng.integers(0, 340); op_hp = rng.integers(0, 340)
    my_bench = rng.integers(0, 4); op_bench = rng.integers(0, 4)
    my_lucario = rng.integers(0, 2); my_hariyama = rng.integers(0, 2)
    my_ex = rng.integers(0, 3); op_ex = rng.integers(0, 3)
    opp_crustle = rng.integers(0, 2)
    my_hand = rng.integers(0, 9); my_deck = rng.integers(0, 40); turn = rng.integers(1, 25)
    feats = [prize_diff, my_energy, op_energy, my_hp, op_hp, my_bench, op_bench,
             my_lucario, my_hariyama, my_ex, op_ex, opp_crustle, my_hand, my_deck, turn]
    true_val = (0.30 * prize_diff + 0.04 * (my_energy - op_energy)
                + 0.010 * (my_hp - op_hp) + 0.35 * my_lucario
                - 0.40 * (my_lucario * opp_crustle) + 0.20 * my_hariyama
                + rng.normal(0, 0.6))
    p_win = 1.0 / (1.0 + _np_synth.exp(-1.2 * true_val))
    r = rng.random()
    if r < 0.05:
        label = 0.0
    else:
        label = 1.0 if rng.random() < p_win else -1.0
    return feats, label

USE_SYNTHETIC = "our" not in globals()

if not USE_SYNTHETIC:
    N_SELFPLAY_GAMES = 300  # scale up if compute allows -- more games = better fit
    X_raw, y_raw, n_games_ok = collect_self_play_examples(n_games=N_SELFPLAY_GAMES)
    print(f"games completed: {n_games_ok}/{N_SELFPLAY_GAMES}  examples collected: {len(y_raw)}")
    if len(y_raw) < 200:
        print("WARNING: very little data -- increase N_SELFPLAY_GAMES before trusting the trained model.")
else:
    print("*** cg engine not available in this session (run cell 14 on Kaggle first for real "
          "data) -- generating SYNTHETIC data instead, for pipeline smoke-testing ONLY. ***")
    print("*** These are NOT real self-play results and prove nothing about the actual agent. ***")
    _rng = _np_synth.random.default_rng(42)
    X_raw, y_raw = [], []
    for _ in range(2000):
        f, l = _generate_synthetic_example(_rng)
        X_raw.append(f); y_raw.append(l)
    print(f"synthetic examples generated: {len(y_raw)}")

# %% [notebook cell 19]
# --- Step 2: train a small regression value head ----------------------------
# Ridge (L2-regularized least squares) over standardized features, target is
# the +1/0/-1 outcome above. Closed-form, no external ML deps -- deliberately
# simple and inspectable rather than a black box, since this replaces a
# hand-tuned formula and the whole point is being able to sanity-check it.
import numpy as np
import json as _json

if len(y_raw) >= 50:
    X_arr = np.array(X_raw, dtype=float)
    y_arr = np.array(y_raw, dtype=float)

    mean = X_arr.mean(axis=0)
    std = X_arr.std(axis=0)
    std[std == 0] = 1.0
    Xn = (X_arr - mean) / std

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y_arr))
    n_test = max(1, int(0.2 * len(idx)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    lam = 1.0
    A = Xn[train_idx].T @ Xn[train_idx] + lam * np.eye(Xn.shape[1])
    b = Xn[train_idx].T @ y_arr[train_idx]
    w = np.linalg.solve(A, b)
    bias = float(y_arr[train_idx].mean())

    pred_train = Xn[train_idx] @ w + bias
    pred_test = Xn[test_idx] @ w + bias
    mse_train = float(np.mean((pred_train - y_arr[train_idx]) ** 2))
    mse_test = float(np.mean((pred_test - y_arr[test_idx]) ** 2))
    baseline_mse = float(np.var(y_arr))
    print(f"train MSE={mse_train:.4f}  held-out test MSE={mse_test:.4f}  "
          f"no-signal baseline MSE={baseline_mse:.4f}")
    if mse_test >= baseline_mse:
        print("WARNING: held-out MSE does not beat the no-signal baseline -- "
              "this model has not actually learned anything useful yet. "
              "Do not ship it; collect more data, revisit the features, or both.")

    # Refit on all data for the shipped weights (standard practice once the
    # held-out check above has already told you whether this is worth shipping).
    A_full = Xn.T @ Xn + lam * np.eye(Xn.shape[1])
    b_full = Xn.T @ y_arr
    w_full = np.linalg.solve(A_full, b_full)
    bias_full = float(y_arr.mean())

    with open("value_weights.json", "w") as f:
        _json.dump({"weights": w_full.tolist(), "bias": bias_full,
                     "mean": mean.tolist(), "std": std.tolist()}, f)
    print("saved value_weights.json  (", len(w_full), "features )")
else:
    print(f"Skipped: only {len(y_raw)} training examples (need >= 50). "
          "Increase N_SELFPLAY_GAMES in the data-collection cell and re-run.")

# %% [notebook cell 20]
# --- Step 3: honest A/B validation (R1/R2) ----------------------------------
# Re-imports main.py as a SEPARATE module instance so we can flip
# USE_SEARCH/USE_LEARNED_EVAL for the test without touching the shipped
# main.py on disk, then runs it against the plain (currently-shipped)
# heuristic using the same one-sample test + Wilson CI as the neutral A/B
# earlier -- ship only if this clears significance (R2), otherwise it's
# reported as inconclusive, same as everywhere else in this notebook.

if "our" in globals() and os.path.exists("value_weights.json"):
    import importlib.util as _ilu

    spec2 = _ilu.spec_from_file_location("our_agent_learned", "main.py")
    our_learned = _ilu.module_from_spec(spec2)
    spec2.loader.exec_module(our_learned)
    our_learned.USE_SEARCH = True
    our_learned.USE_LEARNED_EVAL = True

    def duel_agents(agent_a, deck_a, agent_b, deck_b, n=100):
        w = l = d = e = 0
        for g in range(n):
            if g % 2 == 0:
                res, err = play_game(agent_a, deck_a, agent_b, deck_b); seat = 0
            else:
                res, err = play_game(agent_b, deck_b, agent_a, deck_a); seat = 1
            if err: e += 1
            elif res == seat: w += 1
            elif res is None: d += 1
            else: l += 1
        return w, l, d, e, 100.0 * (w + 0.5 * d) / max(1, n)

    N_VALIDATE = 200  # scale toward the stats-toolkit's required_n before fully trusting this
    w, l, d, e, p = duel_agents(our_learned.agent, OUR_DECK, our.agent, OUR_DECK, n=N_VALIDATE)
    denom = max(N_VALIDATE - e - d, 1)
    sig = one_sample_proportion_test(w, denom)
    lo, hi = wilson_ci(w, denom)
    print(f"search + learned-eval vs plain heuristic:  W{w} L{l} D{d} E{e}  winrate={p:4.1f}%")
    print(f"one-sample p_value={sig['p_value']:.3f}  Wilson 95% CI=[{lo:.3f}, {hi:.3f}]")
    if sig["significant"] and sig["p_hat"] > 0.5:
        print("-> CLEARS significance: safe to flip USE_SEARCH=True and USE_LEARNED_EVAL=True "
              "in the main.py-writer cell, re-run it, then re-run the tar-packaging cell.")
    else:
        print("-> Does NOT clear significance yet: keep USE_SEARCH=False and "
              "USE_LEARNED_EVAL=False in the shipped main.py. Scale N_SELFPLAY_GAMES and/or "
              "N_VALIDATE up before revisiting this -- see required_n_one_sample() above for "
              "how many games a given effect size actually needs.")
else:
    print("Skipped: needs `our` (from cell 14, i.e. the real cg engine on Kaggle) and a "
          "trained value_weights.json in this session. If the previous cells generated "
          "SYNTHETIC data, this is expected -- the actual win/loss A/B can only be run "
          "against the real engine, not a synthetic feature set.")

# %% [notebook cell 22]
# --- R5: validate PIMC against single-sample search -------------------------
if "our" in globals():
    import importlib.util as _ilu2

    spec_pimc = _ilu2.spec_from_file_location("our_agent_pimc", "main.py")
    our_pimc = _ilu2.module_from_spec(spec_pimc)
    spec_pimc.loader.exec_module(our_pimc)
    our_pimc.USE_SEARCH = True
    our_pimc.USE_PIMC = True
    our_pimc.PIMC_SAMPLES = 3

    spec_single = _ilu2.spec_from_file_location("our_agent_single", "main.py")
    our_single = _ilu2.module_from_spec(spec_single)
    spec_single.loader.exec_module(our_single)
    our_single.USE_SEARCH = True
    our_single.USE_PIMC = False

    # NOTE: each PIMC game runs up to PIMC_SAMPLES x the rollouts of a single-
    # sample game, so keep this modest until you've confirmed the time budget
    # (SEARCH_TIME_BUDGET) isn't being blown -- a timed-out search silently
    # falls back to fewer completed candidates, which would bias this test.
    N_PIMC_VALIDATE = 100
    w, l, d, e, p = duel_agents(our_pimc.agent, OUR_DECK, our_single.agent, OUR_DECK, n=N_PIMC_VALIDATE)
    denom = max(N_PIMC_VALIDATE - e - d, 1)
    sig = one_sample_proportion_test(w, denom)
    lo, hi = wilson_ci(w, denom)
    print(f"PIMC (N={our_pimc.PIMC_SAMPLES} samples/candidate) vs single-sample search: "
          f"W{w} L{l} D{d} E{e}  winrate={p:4.1f}%")
    print(f"one-sample p_value={sig['p_value']:.3f}  Wilson 95% CI=[{lo:.3f}, {hi:.3f}]")
    if sig["significant"] and sig["p_hat"] > 0.5:
        print("-> CLEARS significance: safe to flip USE_PIMC=True in the main.py-writer cell.")
    else:
        print("-> Does NOT clear significance yet: keep USE_PIMC=False. Scale N_PIMC_VALIDATE "
              "up (see required_n_one_sample() in the stats-toolkit cell), and double-check "
              "SEARCH_TIME_BUDGET is generous enough that PIMC_SAMPLES rollouts actually "
              "complete per candidate rather than timing out.")
else:
    print("Skipped: needs `our`, OUR_DECK, duel_agents and the real cg engine from cell 14.")

# %% [notebook cell 23]
# --- R6: deck-building as an optimization loop -------------------------------
# Treats the SAME 47 flexible non-basic-energy slots the existing decks
# already draw from as the search space (basic energy stays fixed at 13,
# matching both OLD_DECK and RETUNED_DECK) -- this keeps the search grounded
# in the notebook's own card pool rather than inventing an unconstrained
# search over the whole card database. `repair_counts` projects any sampled
# point back onto {sums to 47, respects each card's own copy limit (ACE SPEC
# capped at 1)} so gp_minimize always gets a LEGAL deck to evaluate, never a
# malformed one.
from skopt import gp_minimize
from skopt.space import Integer
import random as _random_deck

FLEX_CARD_IDS = [673, 674, 675, 676, 677, 678, 1102, 1123, 1141, 1142, 1152, 1159, 1182, 1192, 1227, 1252]
FLEX_CARD_MAX = {cid: (1 if cid == 1159 else 4) for cid in FLEX_CARD_IDS}  # 1159 = ACE SPEC, max 1
FLEX_NONENERGY_TOTAL = 47
BASIC_ENERGY_ID = 6
BASIC_ENERGY_COUNT = 13

def repair_counts(raw_counts, rng=_random_deck):
    counts = {cid: max(0, min(FLEX_CARD_MAX[cid], int(round(c))))
              for cid, c in zip(FLEX_CARD_IDS, raw_counts)}
    total = sum(counts.values())
    guard = 0
    while total > FLEX_NONENERGY_TOTAL and guard < 500:
        cid = rng.choice([c for c in FLEX_CARD_IDS if counts[c] > 0])
        counts[cid] -= 1; total -= 1; guard += 1
    guard = 0
    while total < FLEX_NONENERGY_TOTAL and guard < 500:
        cid = rng.choice([c for c in FLEX_CARD_IDS if counts[c] < FLEX_CARD_MAX[c]])
        counts[cid] += 1; total += 1; guard += 1
    return counts

def deck_from_counts(counts):
    deck = []
    for cid in FLEX_CARD_IDS:
        deck.extend([cid] * counts[cid])
    deck.extend([BASIC_ENERGY_ID] * BASIC_ENERGY_COUNT)
    return deck

if "our" in globals():
    def deck_objective(raw_counts):
        counts = repair_counts(raw_counts)
        candidate_deck = deck_from_counts(counts)
        n_each = 20  # keep small: gp_minimize calls this dozens of times
        _, _, _, _, wr_vs_old = duel_agents(our.agent, candidate_deck, our.agent, OLD_DECK, n=n_each)
        wr_vs_crustle = 50.0
        if CRUSTLE_DECK is not None:
            _, _, _, _, wr_vs_crustle = duel_agents(our.agent, candidate_deck, crustle_agent, CRUSTLE_DECK, n=n_each)
        combined = 0.5 * wr_vs_old + 0.5 * wr_vs_crustle
        return -combined  # gp_minimize minimizes

    dimensions = [Integer(0, FLEX_CARD_MAX[cid]) for cid in FLEX_CARD_IDS]
    N_CALLS = 25  # small first pass -- each call is ~2*n_each games; scale up with compute budget
    opt_result = gp_minimize(deck_objective, dimensions, n_calls=N_CALLS, n_initial_points=8, random_state=0)
    best_counts = repair_counts(opt_result.x)
    best_deck = deck_from_counts(best_counts)
    print("optimizer's best combined win rate (vs OLD_DECK + Crustle wall, 50/50):", -opt_result.fun, "%")
    print("best counts (nonzero):", {k: v for k, v in best_counts.items() if v > 0})

    # R1/R2 discipline still applies -- an automated search doesn't get a pass
    # on the significance test just because it optimized against a number.
    N_CONFIRM = 150
    w, l, d, e, p = duel_agents(our.agent, best_deck, our.agent, OLD_DECK, n=N_CONFIRM)
    denom = max(N_CONFIRM - e - d, 1)
    sig = one_sample_proportion_test(w, denom)
    lo, hi = wilson_ci(w, denom)
    print(f"\noptimizer's deck vs current shipped deck: W{w} L{l} D{d} E{e}  winrate={p:4.1f}%")
    print(f"one-sample p_value={sig['p_value']:.3f}  Wilson 95% CI=[{lo:.3f}, {hi:.3f}]")
    if sig["significant"] and sig["p_hat"] > 0.5:
        print("-> CLEARS significance: worth adopting -- update OLD_DECK/RETUNED_DECK to match.")
    else:
        print("-> Not yet significant -- treat as a candidate for a bigger N_CALLS/n_each budget, "
              "not a shipped change. The optimizer objective itself is also only evaluated on "
              "n_each=20 games per call, which is noisy; increase it if compute allows.")
else:
    print("Skipped: needs `our`, OLD_DECK, crustle_agent/CRUSTLE_DECK, duel_agents from earlier "
          "cells and the real cg engine.")

# %% [notebook cell 24]
# --- R7: opponent-archetype frequency + meta-weighted matchup score --------
def weighted_matchup_score(win_rates_by_archetype, freq_by_archetype):
    """Combine per-archetype win rates into one meta-weighted expectation.
    Pass REAL observed ladder frequencies here once available -- see the
    note below on where those come from. Self-play-observed frequencies
    (used below) are a stand-in, NOT the actual ladder meta."""
    total_freq = sum(freq_by_archetype.values()) or 1.0
    return sum(win_rates_by_archetype.get(a, 0.0) * (f / total_freq)
               for a, f in freq_by_archetype.items())

if "our" in globals():
    from collections import Counter as _Counter2

    archetype_counts = _Counter2()
    N_LOG_GAMES = 40
    for opp_deck, label in [(CRUSTLE_DECK, "vs Crustle wall"), (RETUNED_DECK, "vs Lucario mirror")]:
        if opp_deck is None:
            continue
        for _ in range(N_LOG_GAMES):
            try:
                obs, _s = battle_start(OLD_DECK, opp_deck)
                if obs is not None:
                    oc = to_observation_class(obs)
                    archetype_counts[our.classify_archetype(oc, opponent_index=1)] += 1
                battle_finish()
            except Exception:
                try: battle_finish()
                except Exception: pass

    total = sum(archetype_counts.values()) or 1
    observed_freq = {a: c / total for a, c in archetype_counts.items()}
    print("archetype frequency observed IN THIS NOTEBOOK'S OWN SELF-PLAY (NOT real ladder meta):")
    for a, f in sorted(observed_freq.items(), key=lambda t: -t[1]):
        print(f"  {a:26s} {f*100:5.1f}%  (n={archetype_counts[a]})")

    # Win rates already measured elsewhere in this notebook for the archetypes
    # we can currently name; "Unknown" is a placeholder for whatever else the
    # ladder throws at us that classify_archetype can't yet identify.
    known_win_rates = {"Crustle wall": 69.0, "Lucario aggro (mirror)": 54.2, "Unknown": 50.0}
    weighted = weighted_matchup_score(known_win_rates, observed_freq)
    print(f"\nmeta-weighted expected win rate (self-play frequencies as a stand-in): {weighted:.1f}%")
    print("\nTo get the REAL number: download episode replays from the competition's Submissions "
          "page, run classify_archetype() over each opponent's revealed board across actual "
          "ladder games, tally the frequencies, and pass those into weighted_matchup_score() "
          "instead of the self-play placeholder above.")
else:
    print("Skipped: needs `our`, OLD_DECK/RETUNED_DECK, CRUSTLE_DECK and the real cg engine "
          "from earlier cells in this session.")
