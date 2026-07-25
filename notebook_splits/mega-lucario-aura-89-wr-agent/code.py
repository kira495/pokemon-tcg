# Extracted from mega-lucario-aura-89-wr-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
"""Mega Lucario ex агент — монолитная версия без вспомогательных функций.

Колода: Riolu → Mega Lucario ex (270 урона за 2 Fighting энергии).
Стратегия: эволюция в Mega Lucario ex, накопление 2 энергий, атака 270 урона.
"""

import os
from collections import defaultdict

from cg.api import (
    AreaType,
    CardType,
    EnergyType,
    Observation,
    OptionType,
    SelectContext,
    all_card_data,
    all_attack,
    to_observation_class,
)


def read_deck_csv():
    file_path = "deck.csv"
    if not os.path.exists(file_path):
        file_path = "/kaggle_simulations/agent/" + file_path
    with open(file_path, "r") as f:
        lines = f.read().split("\n")
    return [int(lines[i]) for i in range(60)]


DECK = read_deck_csv()

_ALL_CARDS = all_card_data()
CARD_TABLE = {c.cardId: c for c in _ALL_CARDS}
_ALL_ATTACKS = all_attack()
ATTACK_TABLE = {a.attackId: a for a in _ALL_ATTACKS}

# Идентификаторы карт колоды
RIOLU = 677
RIOLU_ALT = 333
MEGA_LUCARIO_EX = 678
MARSHADOW = 681
CARMINE = 1192
BOSS_ORDERS = 1182
CIPHERMANIAC = 1188
BUDDY_BUDDY_POFFIN = 1086
FIGHTING_GONG = 1142
ULTRA_BALL = 1121
FIGHTING_ENERGY = 6
MY_ENERGY = EnergyType.FIGHTING


def get_card(obs, area, index, player_index):
    ps = obs.current.players[player_index]
    if area == AreaType.HAND:
        return ps.hand[index] if ps.hand else None
    elif area == AreaType.DISCARD:
        return ps.discard[index]
    elif area == AreaType.ACTIVE:
        return ps.active[index]
    elif area == AreaType.BENCH:
        return ps.bench[index]
    elif area == AreaType.STADIUM:
        return obs.current.stadium[index]
    elif area == AreaType.LOOKING:
        return obs.current.looking[index] if obs.current.looking else None
    return None


def prize_value(pokemon):
    data = CARD_TABLE.get(pokemon.id)
    if not data:
        return 1
    if data.megaEx:
        return 3
    if data.ex:
        return 2
    return 1


def effective_damage(base_damage, target_pokemon):
    data = CARD_TABLE.get(target_pokemon.id)
    damage = base_damage
    if data:
        if data.weakness == MY_ENERGY:
            damage *= 2
        elif data.resistance == MY_ENERGY:
            damage -= 30
    return max(0, damage)


def target_score(op_pokemon):
    if op_pokemon.hp <= 0:
        return 0
    score = 0
    data = CARD_TABLE.get(op_pokemon.id)
    pv = prize_value(op_pokemon)
    score += pv * 1000
    if data and data.weakness == MY_ENERGY:
        score += 500
    score += len(op_pokemon.energies) * 100
    score += max(0, 300 - op_pokemon.hp)
    if data and data.stage2:
        score += 150
    elif data and data.stage1:
        score += 70
    return score


def agent(obs_dict):
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return DECK

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]
    my_prize_left = len(my_state.prize)
    op_prize_left = len(op_state.prize)
    my_active = my_state.active[0] if my_state.active else None
    op_active = op_state.active[0] if op_state.active else None

    hand_counts = defaultdict(int)
    for card in my_state.hand:
        hand_counts[card.id] += 1

    field_counts = defaultdict(int)
    for card in my_state.active + my_state.bench:
        if card is not None:
            field_counts[card.id] += 1

    scores = []
    for o in select.option:
        score = 0

        if o.type == OptionType.NUMBER:
            score = o.number if o.number is not None else 0

        elif o.type == OptionType.YES:
            score = 10
        elif o.type == OptionType.NO:
            score = -5

        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is None:
                score = 0
            elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                if card.id in (RIOLU, RIOLU_ALT):
                    score = 100
                elif card.id == MARSHADOW:
                    score = 50
                else:
                    score = 10
            elif context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
                if hasattr(card, "maxHp") and card.maxHp > 0:
                    score = card.maxHp
                    if card.id == MEGA_LUCARIO_EX:
                        score += 500
                    score += len(card.energies) * 50
                else:
                    score = 10
            elif context in (SelectContext.DAMAGE, SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY):
                score = target_score(card)
            elif context == SelectContext.TO_HAND:
                score = 50
                if card.id == MEGA_LUCARIO_EX:
                    score += 300
                elif card.id in (RIOLU, RIOLU_ALT):
                    score += 200
                elif card.id == MARSHADOW:
                    score += 100
                elif card.id in (CARMINE, BOSS_ORDERS, CIPHERMANIAC):
                    score += 150
                elif card.id == FIGHTING_ENERGY:
                    score += 120
            elif context == SelectContext.ATTACH_FROM:
                if hasattr(card, "maxHp"):
                    score = 100
                    if card == my_active:
                        score += 200
                    if card.id == MEGA_LUCARIO_EX:
                        score += 100
                else:
                    score = 50
            elif context == SelectContext.DISCARD:
                if card.id == FIGHTING_ENERGY:
                    score = 10
                else:
                    score = 1
            elif context == SelectContext.DAMAGE_COUNTER:
                score = target_score(card)
            elif context == SelectContext.HEAL:
                if hasattr(card, "hp"):
                    score = max(0, 100 - card.hp)
                else:
                    score = 0
            else:
                score = 5

        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            if card is None:
                score = 0
            else:
                data = CARD_TABLE.get(card.id)
                if data is None:
                    score = 100
                elif data.cardType == CardType.POKEMON:
                    score = 5000
                    if field_counts[card.id] >= 2 and card.id not in (RIOLU, RIOLU_ALT):
                        score -= 2000
                elif data.cardType == CardType.SUPPORTER:
                    score = 3000
                    if card.id == CARMINE:
                        score += 500
                    elif card.id == BOSS_ORDERS:
                        score += 300
                elif data.cardType == CardType.ITEM:
                    score = 2500
                    if card.id == BUDDY_BUDDY_POFFIN:
                        riolu_count = sum(1 for c in my_state.active + my_state.bench if c and c.id in (RIOLU, RIOLU_ALT))
                        if riolu_count < 2:
                            score += 800
                        else:
                            score -= 1000
                    elif card.id == FIGHTING_GONG:
                        score += 500
                    elif card.id == ULTRA_BALL:
                        score += 400
                else:
                    score = 1000

        elif o.type == OptionType.ATTACH:
            score = 1500
            if my_active and my_active.energies and op_active:
                for atk_id in (CARD_TABLE.get(my_active.id, CARD_TABLE.get(0)).attacks if CARD_TABLE.get(my_active.id) else []):
                    atk_data = ATTACK_TABLE.get(atk_id)
                    if atk_data and atk_data.damage > 0:
                        if len(my_active.energies) >= len(atk_data.energies):
                            damage = effective_damage(atk_data.damage, op_active)
                            if damage >= op_active.hp:
                                score = -500
                                break
            if score > 0:
                if o.inPlayArea == AreaType.ACTIVE:
                    score += 500
                    if my_active and my_active.id == MEGA_LUCARIO_EX:
                        if len(my_active.energies) < 2:
                            score += 1000
                else:
                    pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
                    if pokemon and pokemon.id == MEGA_LUCARIO_EX:
                        score += 300

        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if pokemon is None:
                score = 0
            else:
                score = 4000
                if pokemon.id in (RIOLU, RIOLU_ALT) and hand_counts[MEGA_LUCARIO_EX] > 0:
                    score += 2000
                score += len(pokemon.energies) * 100

        elif o.type == OptionType.ABILITY:
            score = 800

        elif o.type == OptionType.RETREAT:
            if my_active is None:
                score = -100
            elif my_active.hp <= 30 and len(my_state.bench) > 0:
                score = 500
            else:
                score = -200

        elif o.type == OptionType.ATTACK:
            if my_active is None or op_active is None:
                score = 0
            else:
                score = 1800
                score += target_score(op_active)
                atk_data = ATTACK_TABLE.get(o.attackId)
                if atk_data:
                    damage = effective_damage(atk_data.damage, op_active)
                    if damage >= op_active.hp:
                        score += 8000
                        pv = prize_value(op_active)
                        if pv >= op_prize_left:
                            score += 50000
                    else:
                        score += min(damage, 500)
                if my_active.hp <= 50:
                    score += 1000

        elif o.type == OptionType.END:
            score = -50

        else:
            score = 0

        scores.append(score)

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return ranked[:select.maxCount]
