import sys, os, random

_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
for _p in (_here, os.path.join(_here, "cg"), "/kaggle_simulations/agent", "/kaggle_simulations/agent/cg"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cg import api

_card_cache = {}
_attack_cache = {}
_cache_ready = False

def _init_cache():
    global _cache_ready
    if _cache_ready:
        return
    for c in api.all_card_data():
        _card_cache[c.cardId] = c
    for a in api.all_attack():
        _attack_cache[a.attackId] = a
    _cache_ready = True

def _all_pokemon(player):
    r = []
    if player.active and player.active[0]:
        r.append(player.active[0])
    for b in player.bench:
        if b:
            r.append(b)
    return r

def _attack_value(attack):
    if attack is None:
        return -1
    cost = max(len(attack.energies), 1)
    return attack.damage / cost + attack.damage * 0.5

def _choose(obs, select):
    options = select.option
    n = len(options)
    max_count = select.maxCount
    min_count = select.minCount
    state = obs.current

    ATTACK, ATTACH, PLAY, EVOLVE, ABILITY, RETREAT, END = 13, 8, 7, 9, 10, 12, 14

    by_type = {}
    for i, opt in enumerate(options):
        by_type.setdefault(opt.type, []).append(i)

    me = None
    opp = None
    prize_diff = 0
    active_low_hp = False

    if state is not None:
        mi = state.yourIndex
        me = state.players[mi]
        opp = state.players[1 - mi]
        prize_diff = len(opp.prize) - len(me.prize)
        if me.active and me.active[0]:
            a = me.active[0]
            if a.maxHp > 0 and a.hp <= a.maxHp * 0.35:
                active_low_hp = True

    if RETREAT in by_type and max_count == 1 and active_low_hp and prize_diff >= 0 and state is not None and not state.retreated:
        if me and len([b for b in me.bench if b]) > 0:
            return [by_type[RETREAT][0]]

    if ATTACK in by_type and max_count == 1:
        best_i = by_type[ATTACK][0]
        best_v = -999
        for i in by_type[ATTACK]:
            atk = _attack_cache.get(options[i].attackId)
            v = _attack_value(atk)
            if v > best_v:
                best_v = v
                best_i = i
        return [best_i]

    if EVOLVE in by_type and max_count == 1:
        return [by_type[EVOLVE][0]]

    if ABILITY in by_type and max_count == 1:
        return [by_type[ABILITY][0]]

    if ATTACH in by_type and max_count == 1:
        ACTIVE_AREA = 4
        active_attach = [i for i in by_type[ATTACH] if options[i].inPlayArea == ACTIVE_AREA]
        if active_attach:
            return [active_attach[0]]
        return [by_type[ATTACH][0]]

    if PLAY in by_type and max_count == 1:
        return [by_type[PLAY][0]]

    if END in by_type and max_count == 1:
        return [by_type[END][0]]

    count = max(min_count, 1) if min_count > 0 else max_count
    return random.sample(list(range(n)), min(count, n))

def agent(obs_dict: dict) -> list[int]:
    _init_cache()
    obs = api.to_observation_class(obs_dict)
    select = obs.select
    if select is None:
        return []
    if len(select.option) == 0:
        return []
    return _choose(obs, select)