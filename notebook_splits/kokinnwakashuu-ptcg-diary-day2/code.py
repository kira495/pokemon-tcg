# Extracted from kokinnwakashuu__ptcg-diary-day2.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import glob
import os
import sys

for path in [
    "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg",
    "/kaggle/input/pokemon-tcg-ai-battle/sample_submission/cg",
]:
    if os.path.isdir(path):
        cg_path = path
        break
else:
    cg_path = glob.glob("/kaggle/input/**/sample_submission/cg", recursive=True)[0]

sys.path.insert(0, os.path.dirname(cg_path))

from cg.game import battle_start, battle_select, battle_finish
print("cg ready")

# %% [notebook cell 5]
# [IPython cell magic] %%writefile deck.csv
678
678
678
678
677
677
677
677
673
673
673
674
674
674
676
676
676
675
675
1102
1102
1102
1102
1152
1152
1152
1152
1192
1192
1192
1192
1142
1142
1142
1123
1123
1123
1141
1141
1227
1227
1227
1252
1252
1182
1182
1159
6
6
6
6
6
6
6
6
6
6
6
6
6

# %% [notebook cell 6]
# [IPython cell magic] %%writefile main.py
import os
import sys
import random
from collections import defaultdict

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
# Keep this False for your first safe submissions. It ships the proven
# heuristic, hardened against crashes. Turn it on ONLY after you have verified
# locally (see local_harness.py -> smoke_test_search) that search_begin works
# in your SDK build and stays within the per-turn time budget. The agent always
# falls back to the heuristic on any search error, so it can never crash even
# if you enable it before fully validating.
USE_SEARCH = False
SEARCH_TIME_BUDGET = 1.5     # seconds, soft cap per decision when searching
SEARCH_MAX_CANDIDATES = 6    # how many first-actions to roll out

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
# Setup-bench / discard / damage-counter scoring. The gold rival agent does NOT
# score these (engine default), and in the mirror it's the ONLY thing that
# differs from this agent -- yet it wins ~70-30. So this is defaulted OFF as the
# suspected regression. A/B it vs that agent (head_to_head) and set True only if
# ON measurably wins.
EXTRA_CONTEXTS = False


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
                elif EXTRA_CONTEXTS and (context == SelectContext.SETUP_BENCH_POKEMON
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
                elif EXTRA_CONTEXTS and context == SelectContext.DISCARD:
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
                elif EXTRA_CONTEXTS and (context == SelectContext.DAMAGE_COUNTER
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
def evaluate_state(obs):
    """Heuristic value of a board from our perspective. Higher = better."""
    st = obs.current
    if st is None:
        return 0.0
    me = st.players[st.yourIndex]
    op = st.players[1 - st.yourIndex]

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


def search_plan(obs_dict, obs):
    """Optional single-turn forward search using the engine's forward model.

    Strategy (kept simple and robust): for the top few first-actions ranked by
    the heuristic, force each one, then GREEDILY complete the rest of our turn
    inside the simulator, and score the resulting board with evaluate_state().
    Pick the first-action whose rollout yields the best board. This turns the
    pure 1-ply greedy policy into "1-step lookahead + greedy completion".

    Returns a list[int] selection, or None to defer to the heuristic.

    NOTE: search_begin's exact input semantics depend on your SDK build. We pass
    obs.search_begin_input when present. Everything is wrapped so any failure
    cleanly defers to the heuristic -- the agent can never crash from search.
    """
    import time
    if not (_SEARCH_OK and USE_SEARCH):
        return None
    select = obs.select
    if select is None or select.context != SelectContext.MAIN:
        return None

    t0 = time.time()
    sbi = getattr(obs, "search_begin_input", None) or obs_dict.get("search_begin_input")
    if sbi is None:
        return None

    base_order = heuristic_agent(obs)  # heuristic ranking of first actions
    candidates = base_order[:SEARCH_MAX_CANDIDATES]

    best_idx, best_val = None, float("-inf")
    for first in candidates:
        if time.time() - t0 > SEARCH_TIME_BUDGET:
            break
        sid = None
        try:
            # Begin a fresh determinized search rooted at the current state.
            res = search_begin(sbi)  # SDK-specific; see local_harness smoke test
            if getattr(res, "error", 0) != 0 or res.state is None:
                return None
            sid = res.state.searchId
            cur = res.state.observation

            # Apply our chosen first action, then greedily finish the turn.
            sel = [first]
            steps = 0
            while steps < 40:
                ar = search_step(sid, sel)
                if getattr(ar, "error", 0) != 0 or ar.state is None:
                    break
                cur = ar.state.observation
                # Stop when the turn is no longer ours, or game ended.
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
                    ar = search_step(sid, sel)
                    if ar.state is not None:
                        cur = ar.state.observation
                    break

            val = evaluate_state(cur)
            if val > best_val:
                best_val, best_idx = val, first
        except Exception:
            return None
        finally:
            try:
                if sid is not None:
                    search_release(sid)
            except Exception:
                pass

    if best_idx is None:
        return None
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

# %% [notebook cell 8]
# [IPython cell magic] %%writefile day1_main.py
from __future__ import annotations
import os, sys, time, random
from collections import defaultdict

from cg.api import (
    AreaType, Card, CardType, EnergyType, Observation, OptionType,
    Pokemon, SelectContext, all_card_data, to_observation_class,
)

# ---------- Forward Search API (optional) ----------
_SEARCH_OK = False
try:
    from cg.api import search_begin, search_step, search_end, SearchState
    _SEARCH_OK = True
except Exception:
    pass

# ============================================================
# CONFIGURATION
# ============================================================
USE_SEARCH      = False
SEARCH_BUDGET   = 1.8        # seconds per decision
SEARCH_CANDS    = 6          # top-k actions to evaluate
SEARCH_DEPTH    = 40         # max forward steps
LOW_DECK        = 8          # anti-deckout threshold
MEGA_BRAVE_ID   = 983        # attack ID for Mega Brave
CRUSTLE_AWARE   = True       # route around Crustle's anti-ex wall
MAX_TURN_ACTIONS = 45        # anti-stall guard

# ============================================================
# CARD IDS  (Mega Lucario ex Deck)
# ============================================================
class C:
    MAKUHITA             = 673
    HARIYAMA             = 674
    LUNATONE             = 675
    SOLROCK              = 676
    RIOLU                = 677
    MEGA_LUCARIO_EX      = 678
    CRUSTLE              = 345
    BASIC_FIGHTING       = 6
    DUSK_BALL            = 1102
    SWITCH               = 1123
    PREMIUM_POWER_PRO    = 1141
    FIGHTING_GONG        = 1142
    POKE_PAD             = 1152
    HERO_CAPE            = 1159
    BOSS_ORDERS          = 1182
    CARMINE              = 1192
    LILLIE_DETERMINATION = 1227
    GRAVITY_MOUNTAIN     = 1252
    LUMIOSE_CITY         = 1267
    LILLIES_PEARL        = 1172
    LEGACY_ENERGY        = 12

# ---------- Hardcoded deck (60 cards) ----------
MY_DECK = [
    673,673, 674,674, 675,675, 676,676,676,
    677,677,677, 678,678,678,678,
    1102,1102,1102,1102, 1123,1123,
    1141,1141,1141,1141, 1142,1142,1142,1142,
    1152,1152,1152,1152, 1159,
    1182,1182, 1192,1192,1192,1192,
    1227,1227,1227,1227, 1252,1252,
    6,6,6,6,6,6,6,6,6,6,6,6,6,
]

# ---------- Card metadata ----------
_all = all_card_data()
CARD_DB = {c.cardId: c for c in _all}

# ---------- Global state ----------
_plan    = None
_turn    = -1
_ab_used = False

# ============================================================
# HELPERS
# ============================================================
def _get(obs, area, idx, pi):
    try:
        ps = obs.current.players[pi]
        match area:
            case AreaType.DECK:    return obs.select.deck[idx]
            case AreaType.HAND:    return ps.hand[idx]
            case AreaType.DISCARD: return ps.discard[idx]
            case AreaType.ACTIVE:  return ps.active[idx]
            case AreaType.BENCH:   return ps.bench[idx]
            case AreaType.PRIZE:   return ps.prize[idx]
            case AreaType.STADIUM: return obs.current.stadium[idx]
            case AreaType.LOOKING: return obs.current.looking[idx]
    except Exception:
        pass
    return None

def _prizes(p):
    d = CARD_DB.get(p.id)
    if d is None: return 1
    n = 3 if d.megaEx else 2 if d.ex else 1
    for c in p.energyCards:
        if c.id == C.LEGACY_ENERGY: n -= 1
    for c in p.tools:
        if c.id == C.LILLIES_PEARL and d.name and "Lillie" in d.name: n -= 1
    return max(0, n)

def _tgt_score(p):
    d = CARD_DB.get(p.id)
    s = _prizes(p) * 1000 + len(p.energies) * 150 + len(p.tools) * 100
    if d:
        s += 250 if d.stage2 else 130 if d.stage1 else 0
    if p.id in (144, 322, 323, 337): s -= 200
    if p.id == 112 and len(p.energies) >= 1: s += 300
    s += p.hp
    return s

# ============================================================
# ATTACK PLAN
# ============================================================
class Plan:
    __slots__ = ('atk','tgt','aidx','rhp','need_e')
    def __init__(self, atk=-1, tgt=-1, aidx=-1, rhp=-1, ne=False):
        self.atk=atk; self.tgt=tgt; self.aidx=aidx; self.rhp=rhp; self.need_e=ne

# ============================================================
# POLICY ENGINE
# ============================================================
class Policy:
    def __init__(self, obs):
        self.obs = obs
        self.st  = obs.current
        self.sel = obs.select
        self.ctx = self.sel.context
        self.mi  = self.st.yourIndex
        self.me  = self.st.players[self.mi]
        self.op  = self.st.players[1 - self.mi]
        self.mp  = len(self.me.prize)
        self.fc  = defaultdict(int)
        self.hc  = defaultdict(int)
        self.dc  = defaultdict(int)
        self.rdy_luc = False
        self.rdy_har = False
        self.sw = False; self.gust = False
        self.atk = False; self.mb = False
        self.sid = self.st.stadium[0].id if self.st.stadium else 0
        self.facing_crustle = any(p is not None and p.id == C.CRUSTLE for p in (self.op.active + self.op.bench))
        self._count(); self._scan()

    def choose(self):
        global _plan
        if self.ctx == SelectContext.MAIN:
            _plan = self._make_plan()
        scores = [self._sc(o) for o in self.sel.option]
        self._last_scores = scores
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        self._track_ab(ranked)
        return ranked

    # ---------- counting ----------
    def _count(self):
        for p in self.me.active + self.me.bench:
            if p is None: continue
            self.fc[p.id] += 1
            if p.id in (C.MAKUHITA, C.HARIYAMA) and len(p.energies) >= 3: self.rdy_har = True
            if p.id in (C.RIOLU, C.MEGA_LUCARIO_EX) and len(p.energies) >= 2: self.rdy_luc = True
        for c in self.me.hand:    self.hc[c.id] += 1
        for c in self.me.discard: self.dc[c.id] += 1

    def _scan(self):
        if self.ctx != SelectContext.MAIN: return
        for o in self.sel.option:
            if o.type == OptionType.PLAY:
                c = _get(self.obs, AreaType.HAND, o.index, self.mi)
                if c and c.id == C.SWITCH: self.sw = True
                if c and c.id == C.BOSS_ORDERS: self.gust = True
            elif o.type == OptionType.EVOLVE:
                c = _get(self.obs, AreaType.HAND, o.index, self.mi)
                if c and c.id == C.HARIYAMA: self.gust = True
            elif o.type == OptionType.RETREAT: self.sw = True
            elif o.type == OptionType.ATTACK:
                self.atk = True
                if o.attackId == MEGA_BRAVE_ID: self.mb = True

    # ---------- attack plan ----------
    def _base_atk(self, p, ai, bi):
        er = bd = bs = 0
        if p.id == C.MEGA_LUCARIO_EX:
            if ai == 0: er, bd = 1, 130; bs += 60 * min(3, self.dc[C.BASIC_FIGHTING])
            else:       er, bd = 2, 270
            if self.mp in (2, 3): bs -= 500
        elif ai == 1: return None
        elif p.id == C.HARIYAMA: er, bd = 3, 210
        elif p.id == C.MAKUHITA:
            if not self._can_evo(bi): return None
            er, bd, bs = 3, 210, -100
        elif p.id == C.SOLROCK and self.fc[C.LUNATONE] >= 1: er, bd = 1, 70
        return (er, bd, bs) if bd > 0 else None

    def _can_evo(self, bi):
        for o in self.sel.option:
            if o.type != OptionType.EVOLVE: continue
            ti = o.inPlayIndex + (1 if o.inPlayArea == AreaType.BENCH else 0)
            if ti == bi: return True
        return False

    def _make_plan(self):
        best_s, best_p = -1, Plan()
        if self.st.turn < 2: return best_p
        board_me = [self.me.active[0]] + list(self.me.bench) if self.me.active else list(self.me.bench)
        board_op = [self.op.active[0]] + list(self.op.bench) if self.op.active else list(self.op.bench)
        for ai_idx, mp in enumerate(board_me):
            if mp is None: continue
            if ai_idx != 0 and not self.sw: break
            for aidx in range(2):
                r = self._base_atk(mp, aidx, ai_idx)
                if r is None: continue
                er, bd, bs = r
                ec = len(mp.energies)
                if aidx == 1 and ai_idx == 0 and ec >= 2 and not self.mb: break
                ne = False
                if ec < er:
                    if self.hc[C.BASIC_FIGHTING] >= 1 and not self.st.energyAttached:
                        ec += 1; ne = ec >= er
                    if not ne: continue
                for ti, op in enumerate(board_op):
                    if op is None: continue
                    if ti != 0 and not self.gust: break
                    dmg = bd
                    d = CARD_DB.get(op.id)
                    if d:
                        if d.weakness == EnergyType.FIGHTING: dmg *= 2
                        elif d.resistance == EnergyType.FIGHTING: dmg -= 30
                    my_data = CARD_DB.get(mp.id)
                    crustle_immune = (
                        CRUSTLE_AWARE
                        and op.id == C.CRUSTLE
                        and my_data is not None
                        and (my_data.ex or my_data.megaEx)
                    )
                    if crustle_immune:
                        dmg = 0
                    sc = _tgt_score(op)
                    pr = _prizes(op) if op.hp <= dmg else 0
                    if pr == 0: sc *= dmg / max(1, op.hp)
                    if len(self.op.prize) <= pr: sc = 50000
                    if crustle_immune:
                        sc = -10000
                    sc += bs + (220 if ai_idx == 0 else 0) + (300 if ti == 0 else 0) + ec
                    if sc > best_s:
                        best_s = sc
                        best_p = Plan(ai_idx, ti, aidx, op.hp - dmg, ne)
        return best_p

    # ---------- energy targeting ----------
    def _e_sc(self, p, active):
        ec = len(p.energies); s = 8000 + (10 if active else 0)
        if p.id in (C.MAKUHITA, C.HARIYAMA):
            s += (1 if p.id == C.HARIYAMA else 0) + (100 if ec < 3 else 0) - (50 if self.rdy_har else 0)
            if self.facing_crustle and ec < 3:
                s += 900
        elif p.id == C.LUNATONE: s -= 100
        elif p.id == C.SOLROCK: s += 20 if ec < 1 else -100
        elif p.id in (C.RIOLU, C.MEGA_LUCARIO_EX):
            s += (1 if p.id == C.MEGA_LUCARIO_EX else 0) + (100 if ec < 2 else 0) - (50 if self.rdy_luc else 0)
            if self.facing_crustle:
                s -= 500
        return s

    def _low(self): return self.me.deckCount <= LOW_DECK

    # ---------- option scoring ----------
    def _sc(self, o):
        t = o.type
        if t == OptionType.NUMBER: return o.number
        if t == OptionType.YES: return 100 if self.ctx == SelectContext.IS_FIRST else 1
        if t == OptionType.NO: return 0
        if t == OptionType.CARD:   return self._sc_card(o)
        if t == OptionType.PLAY:   return self._sc_play(o)
        if t == OptionType.ATTACH: return self._sc_attach(o)
        if t == OptionType.EVOLVE: return self._sc_evolve(o)
        if t == OptionType.ABILITY: return self._sc_ability(o)
        if t == OptionType.RETREAT:
            return 2000 if _plan and _plan.atk >= 1 else -1
        if t == OptionType.ATTACK:
            if _plan and _plan.aidx == 1: return 1100 if o.attackId == MEGA_BRAVE_ID else 1000
            return 1100 if o.attackId != MEGA_BRAVE_ID else 1000
        return 0

    def _sc_card(self, o):
        c = _get(self.obs, o.area, o.index, o.playerIndex)
        if c is None: return 0
        if self.ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if o.playerIndex != self.mi:
                return 100 if _plan and o.index == _plan.tgt - 1 else 0
            if not isinstance(c, Pokemon): return 0
            s = len(c.energies) * 2
            if _plan and o.index == _plan.atk - 1: s += 100
            if c.id == C.MEGA_LUCARIO_EX: s += 8 if self.mp in (2,3) else 20
            elif c.id == C.HARIYAMA and len(c.energies) >= 2: s += 15
            elif c.id == C.MAKUHITA and len(c.energies) >= 2: s += 10
            elif c.id == C.SOLROCK: s += 5
            elif c.id == C.RIOLU: s += 4
            return s
        if self.ctx == SelectContext.SETUP_ACTIVE_POKEMON:
            if c.id == C.SOLROCK: return 2 if self.st.firstPlayer == self.mi else 4
            if c.id == C.RIOLU: return 3
            if c.id == C.MAKUHITA: return 1
            return 0
        if self.ctx == SelectContext.TO_HAND:
            s = 200 - self.hc.get(c.id, 0) * 100
            cid = c.id
            if cid == C.MAKUHITA:
                s += -10 if self.fc[cid] >= 1 else 10
                if self.facing_crustle:
                    s += 200
            elif cid == C.HARIYAMA:
                s += 20 if self.fc[C.MAKUHITA] >= 1 else -20
                if self.facing_crustle:
                    s += 250
            elif cid == C.LUNATONE: s += -250 if self.fc[cid] >= 1 else 60
            elif cid == C.SOLROCK: s += -250 if self.fc[cid] >= 1 else 50
            elif cid == C.RIOLU:
                ll = self.fc[C.RIOLU] + self.fc[C.MEGA_LUCARIO_EX]
                s += -150 if ll >= 2 else (-3 if ll >= 1 else 40)
            elif cid == C.MEGA_LUCARIO_EX: s += 40 if self.fc[C.RIOLU] >= 1 else -15
            elif cid == C.BASIC_FIGHTING: s += 30 if not _ab_used or not self.st.energyAttached else -1
            return s
        if self.ctx == SelectContext.ATTACH_FROM and isinstance(c, Pokemon):
            return self._e_sc(c, o.area == AreaType.ACTIVE)
        return 0

    def _sc_play(self, o):
        c = _get(self.obs, AreaType.HAND, o.index, self.mi)
        if c is None: return 0
        d = CARD_DB.get(c.id)
        if d and d.cardType == CardType.POKEMON:
            if c.id in (C.LUNATONE, C.SOLROCK) and self.fc[c.id] >= 1: return -1
            if c.id == C.RIOLU and self.fc[C.RIOLU] + self.fc[C.MEGA_LUCARIO_EX] >= 2: return -1
            return 20000
        # Trainer
        if c.id == C.SWITCH: return 6000 if _plan and _plan.atk > 0 else -1
        if c.id == C.PREMIUM_POWER_PRO:
            if self.st.supporterPlayed and _plan and _plan.rhp <= 0: return -1
            if not self.atk:
                ok = not self.st.supporterPlayed and self.hc[C.CARMINE] > 0 and self.hc[C.LILLIE_DETERMINATION] == 0 and not self._low()
                return 3050 if ok else -1
            return 5000
        if c.id == C.BOSS_ORDERS:
            if _plan and _plan.tgt >= 1:
                return 3600 if self.facing_crustle else 3200
            return -1
        if c.id == C.CARMINE: return -1 if self._low() else 3000
        if c.id == C.LILLIE_DETERMINATION: return -1 if self._low() else 3100
        if c.id == C.GRAVITY_MOUNTAIN:
            has_s2 = any(p and CARD_DB.get(p.id) and CARD_DB[p.id].stage2
                         for p in (self.op.active + self.op.bench) if p)
            if has_s2: return 3500
            if self.facing_crustle and self.sid:
                return 3400
            return 1200 if self.sid else -1
        return 10000

    def _sc_attach(self, o):
        c = _get(self.obs, AreaType.HAND, o.index, self.mi)
        p = _get(self.obs, o.inPlayArea, o.inPlayIndex, self.mi)
        if not isinstance(p, Pokemon) or c is None: return 0
        if c.id == C.HERO_CAPE:
            s = 7000
            if p.id == C.RIOLU: s += 100
            elif p.id == C.MEGA_LUCARIO_EX: s += 200
            return s
        s = self._e_sc(p, o.inPlayArea == AreaType.ACTIVE)
        bi = o.inPlayIndex if o.inPlayArea == AreaType.ACTIVE else o.inPlayIndex + 1
        if _plan and bi == _plan.atk and _plan.need_e: s += 200
        return s

    def _sc_evolve(self, o):
        p = _get(self.obs, o.inPlayArea, o.inPlayIndex, self.mi)
        if not isinstance(p, Pokemon): return 0
        if p.id == C.MAKUHITA and _plan and _plan.tgt == 0 and not self.facing_crustle: return -1
        if p.id == C.MAKUHITA and self.facing_crustle: return 9600 + len(p.energies)
        return 9000 + len(p.energies)

    def _sc_ability(self, o):
        c = _get(self.obs, o.area, o.index, self.mi)
        if c is None: return 0
        if c.id == C.LUMIOSE_CITY: return 1
        if c.id == C.LUNATONE and self._low(): return -1
        return 30000

    def _track_ab(self, ranked):
        global _ab_used
        if self.ctx != SelectContext.MAIN or not ranked: return
        o = self.sel.option[ranked[0]]
        if o.type == OptionType.ABILITY:
            c = _get(self.obs, o.area, o.index, self.mi)
            if c and c.id == C.LUNATONE: _ab_used = True

# ============================================================
# FORWARD SEARCH
# ============================================================
def _eval_state(obs):
    st = obs.current
    if st is None: return 0.0
    me = st.players[st.yourIndex]; op = st.players[1 - st.yourIndex]
    v  = (len(op.prize) - len(me.prize)) * 10000.0
    for p in ([me.active[0]] if me.active else []) + list(me.bench):
        if p is None: continue
        v += len(p.energies) * 120.0
        if p.id == C.MEGA_LUCARIO_EX: v += 400
        elif p.id == C.HARIYAMA: v += 200
    if me.active and me.active[0]: v += me.active[0].hp
    if op.active and op.active[0]: v -= op.active[0].hp * 1.5
    v += me.handCount * 5
    return v

def _search(obs_dict, obs):
    if not (_SEARCH_OK and USE_SEARCH): return None
    sel = obs.select
    if sel is None or sel.context != SelectContext.MAIN: return None
    sbi = getattr(obs, "search_begin_input", None) or obs_dict.get("search_begin_input")
    if sbi is None: return None
    base = Policy(obs).choose()
    cands = base[:SEARCH_CANDS]
    best_i, best_v = None, float("-inf")
    t0 = time.time()
    for first in cands:
        if time.time() - t0 > SEARCH_BUDGET: break
        sid = None
        try:
            res = search_begin(sbi)
            if getattr(res, "error", 0) != 0 or res.state is None: return None
            sid = res.state.searchId; cur = res.state.observation
            sel_a = [first]; steps = 0
            while steps < SEARCH_DEPTH:
                ar = search_step(sid, sel_a)
                if getattr(ar, "error", 0) != 0 or ar.state is None: break
                cur = ar.state.observation
                if cur.select is None or cur.current is None: break
                if cur.current.result is not None and cur.current.result != -1: break
                if cur.current.yourIndex != obs.current.yourIndex: break
                sub = Policy(cur).choose()
                if cur.select.context != SelectContext.MAIN:
                    sel_a = sub[:max(1, cur.select.minCount)]
                else:
                    sel_a = [sub[0]]
                    if cur.select.option[sub[0]].type == OptionType.END:
                        ar2 = search_step(sid, sel_a)
                        if ar2.state: cur = ar2.state.observation
                        break
                steps += 1
            v = _eval_state(cur)
            if v > best_v: best_v, best_i = v, first
        except Exception:
            return None
        finally:
            try:
                if sid is not None: search_end()
            except Exception: pass
    if best_i is None: return None
    rest = [i for i in base if i != best_i]
    return [best_i] + rest

def _normalize_selection(ordered, scores, select):
    n = len(select.option)
    minc = max(0, min(select.minCount, n))
    maxc = max(minc, min(select.maxCount, n))
    out = []
    seen = set()
    for i in ordered or []:
        if not isinstance(i, int) or i < 0 or i >= n or i in seen:
            continue
        score = scores[i] if scores is not None and i < len(scores) else 0
        if score > 0 or len(out) < minc:
            out.append(i); seen.add(i)
        if len(out) >= maxc:
            break
    for i in range(n):
        if len(out) >= minc:
            break
        if i not in seen:
            out.append(i); seen.add(i)
    return out

# ============================================================
# AGENT ENTRY POINT
# ============================================================
def agent(obs_dict: dict) -> list[int]:
    global _plan, _turn, _ab_used
    try:
        obs = to_observation_class(obs_dict)
    except Exception:
        return MY_DECK if obs_dict.get("select") is None else [0]
    if obs.select is None:
        return MY_DECK
    if _turn != obs.current.turn:
        _turn = obs.current.turn; _ab_used = False; _plan = Plan()
    try:
        if (obs.current is not None and obs.select.context == SelectContext.MAIN
                and getattr(obs.current, "turnActionCount", 0) >= MAX_TURN_ACTIONS):
            for i, opt in enumerate(obs.select.option):
                if opt.type == OptionType.END:
                    return [i]
        ordered = None
        if USE_SEARCH:
            ordered = _search(obs_dict, obs)
        policy = Policy(obs)
        if ordered is None:
            ordered = policy.choose()
        else:
            policy.choose()
        scores = getattr(policy, "_last_scores", None)
        result = _normalize_selection(ordered, scores, obs.select)
        if result:
            return result
        n = len(obs.select.option)
        return list(range(min(max(0, obs.select.minCount), n)))
    except Exception:
        n = len(obs.select.option)
        k = max(0, obs.select.minCount) if n else 0
        return list(range(min(k, n)))

# %% [notebook cell 9]
import importlib.util
import random

from cg.api import to_observation_class

DECK = [int(x) for x in open('deck.csv') if x.strip()]


def random_agent(obs_dict):
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return DECK
    n = len(obs.select.option)
    return random.sample(range(n), obs.select.maxCount)


def run_game(agent0, agent1, deck0=None, deck1=None, max_turns=800):
    deck0 = deck0 or DECK
    deck1 = deck1 or DECK
    obs, start = battle_start(deck0, deck1)
    if obs is None:
        return None, f"start_error:{start.errorPlayer}:{start.errorType}"
    try:
        for _ in range(max_turns):
            for log in obs.get("logs", []):
                if log.get("type") == 23:
                    return int(log["result"]), ""
            cur = obs.get("current") or {}
            agent = agent0 if cur.get("yourIndex", 0) == 0 else agent1
            obs = battle_select(agent(obs))
        return 2, "max_turns"
    except Exception as exc:
        return None, str(exc)
    finally:
        battle_finish()


def bench(agent_a, agent_b, n):
    wins = losses = draws = errors = 0
    for i in range(n):
        if i % 2 == 0:
            result, err = run_game(agent_a, agent_b)
            mine = 0
        else:
            result, err = run_game(agent_b, agent_a)
            mine = 1
        if err:
            errors += 1
        elif result == 2:
            draws += 1
        elif result == mine:
            wins += 1
        else:
            losses += 1
    total = wins + losses + draws
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "errors": errors,
        "win_rate": wins / total if total else 0.0,
    }


def load_agent(path):
    spec = importlib.util.spec_from_file_location("agent_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.agent


day1_agent = load_agent('day1_main.py')
day2_agent = load_agent('main.py')

print('vs random:', bench(day2_agent, random_agent, 20))
print('day2 vs day1:', bench(day2_agent, day1_agent, 20))

mirror = bench(day2_agent, day2_agent, 8)
print('mirror errors:', mirror['errors'])
print('gate:', mirror['errors'] == 0 and bench(day2_agent, random_agent, 20)['win_rate'] >= 0.8)

# %% [notebook cell 11]
import shutil
import tarfile
from pathlib import Path

if os.path.exists('cg'):
    shutil.rmtree('cg')
shutil.copytree(cg_path, 'cg')

with tarfile.open('submission.tar.gz', 'w:gz') as tar:
    tar.add('main.py', arcname='main.py')
    tar.add('deck.csv', arcname='deck.csv')
    for p in Path('cg').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            tar.add(p, arcname=str(Path('cg') / p.relative_to('cg')))

print('submission.tar.gz', round(Path('submission.tar.gz').stat().st_size / 1024), 'KB')
