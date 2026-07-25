# Extracted from naoto714__en-bronzong-evolution-jammer-vs-alakazam.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
54
54
54
54
55
55
55
55
344
344
344
345
345
345
343
343
1086
1086
1086
1086
1121
1121
1121
1121
1152
1152
1152
1152
1097
1097
1123
1123
1123
1123
1182
1182
1182
1182
1189
1189
1189
1189
1225
1225
1225
1225
1227
1227
1227
1227
5
5
5
5
5
5
5
5
5
5

# %% [notebook cell 3]
# [IPython cell magic] %%writefile main.py
from __future__ import annotations

import os
from collections import defaultdict

from cg.api import AreaType, CardType, OptionType, SelectContext, all_card_data, to_observation_class


class C:
    PSYCHIC = 5
    BRONZOR = 54
    BRONZONG = 55
    SHAYMIN = 343
    DWEBBLE = 344
    CRUSTLE = 345
    POFFIN = 1086
    ULTRA = 1121
    STRETCHER = 1097
    SWITCH = 1123
    PAD = 1152
    BOSS = 1182
    SAGE = 1189
    HILDA = 1225
    LILLIE = 1227
    JAM = 58
    ASCENSION = 478


DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, encoding="utf-8") as f:
    my_deck = [int(x) for x in f.read().splitlines() if x.strip()]

cards = {card.cardId: card for card in all_card_data()}
_DIAG = {"calls": 0, "fallback": 0}


def get(obs, area, index, owner):
    try:
        p = obs.current.players[obs.current.yourIndex if owner is None else owner]
        area = AreaType(area)
        if area == AreaType.HAND: return p.hand[index]
        if area == AreaType.DISCARD: return p.discard[index]
        if area == AreaType.ACTIVE: return p.active[index]
        if area == AreaType.BENCH: return p.bench[index]
        if area == AreaType.DECK: return obs.select.deck[index]
        if area == AreaType.STADIUM: return obs.current.stadium[index]
        if area == AreaType.LOOKING: return obs.current.looking[index]
    except Exception:
        return None
    return None


def field(player):
    out = []
    for p in getattr(player, "active", []) or []:
        if p is not None: out.append((0, p))
    for i, p in enumerate(getattr(player, "bench", []) or []):
        if p is not None: out.append((i + 1, p))
    return out


def cid(card): return int(getattr(card, "id", 0) or 0)
def energy(p): return len(getattr(p, "energyCards", None) or getattr(p, "energies", None) or [])
def data(card): return cards.get(cid(card))
def is_ex(p):
    d = data(p)
    return bool(d and (d.ex or d.megaEx))


class Policy:
    def __init__(self, obs):
        self.obs, self.state, self.select = obs, obs.current, obs.select
        self.me_i = self.state.yourIndex
        self.op_i = 1 - self.me_i
        self.me = self.state.players[self.me_i]
        self.op = self.state.players[self.op_i]
        self.active = self.me.active[0] if self.me.active else None
        self.op_active = self.op.active[0] if self.op.active else None
        self.hand, self.board, self.discard = defaultdict(int), defaultdict(int), defaultdict(int)
        self.hand_psychic = 0
        for _, p in field(self.me): self.board[cid(p)] += 1
        for c in self.me.hand or []:
            self.hand[cid(c)] += 1
            self.hand_psychic += int(cid(c) == C.PSYCHIC)
        for c in self.me.discard or []: self.discard[cid(c)] += 1

    def choose(self):
        scores = [self.score(o) for o in self.select.option]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        if self.select.minCount == 0: order = [i for i in order if scores[i] > 0]
        out = order[:self.select.maxCount]
        for i in range(len(scores)):
            if len(out) >= self.select.minCount: break
            if i not in out: out.append(i)
        return out[:self.select.maxCount]

    def score(self, o):
        if o.type == OptionType.NUMBER: return float(o.number or 0)
        if o.type == OptionType.YES: return 100
        if o.type == OptionType.NO: return 30 if self.select.context in (SelectContext.IS_FIRST, SelectContext.MULLIGAN) else 0
        if o.type == OptionType.CARD: return self.score_card(o)
        if o.type == OptionType.PLAY: return self.score_play(o)
        if o.type == OptionType.ATTACH: return self.score_attach(o)
        if o.type == OptionType.EVOLVE: return self.score_evolve(o)
        if o.type == OptionType.RETREAT: return 26000 if self.should_switch() else -1
        if o.type == OptionType.ATTACK: return self.score_attack(o)
        if o.type == OptionType.END: return 1
        return 0

    def score_card(self, o):
        owner = self.me_i if o.playerIndex is None else o.playerIndex
        c = get(self.obs, o.area, o.index, owner)
        if c is None: return 0
        if owner == self.op_i:
            score = getattr(c, "hp", 0) + energy(c) * 300
            if cid(c) in (741, 742, 743): score += 9000
            if o.area == AreaType.BENCH: score += 500
            return score
        ctx = self.select.context
        if ctx == SelectContext.SETUP_ACTIVE_POKEMON:
            return 3200 if cid(c) == C.BRONZOR else 2600 if cid(c) == C.DWEBBLE else 100
        if ctx in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH, SelectContext.TO_FIELD):
            if cid(c) == C.BRONZOR: return 3300 if self.board[C.BRONZOR] + self.board[C.BRONZONG] < 2 else 250
            if cid(c) == C.DWEBBLE: return 2700 if self.board[C.DWEBBLE] + self.board[C.CRUSTLE] < 1 else 200
            if cid(c) == C.SHAYMIN: return 2000 if self.board[C.SHAYMIN] == 0 else 100
        if ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if cid(c) == C.BRONZONG: return 15000 + energy(c) * 4000
            if cid(c) == C.CRUSTLE: return 8000 if self.op_has_ex() else 2000
            return getattr(c, "hp", 0)
        if ctx in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            if cid(c) == C.BRONZONG: return 5000
            if cid(c) == C.CRUSTLE: return 3500
        if ctx == SelectContext.ATTACH_FROM:
            return 7000 if cid(c) == C.BRONZONG else 5000 if cid(c) == C.BRONZOR else 100
        if ctx == SelectContext.TO_HAND:
            return self.hand_score(c)
        if ctx in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
            if cid(c) == C.PSYCHIC: return 500 if self.hand_psychic > 3 else -1200
            if cid(c) in (C.BRONZONG, C.BRONZOR) and self.hand[cid(c)] <= 1: return -2000
            return 100
        return self.hand_score(c) * 0.1

    def hand_score(self, c):
        x = cid(c); base = 100 - self.hand[x] * 20
        if x == C.BRONZONG: return base + (3500 if self.board[C.BRONZOR] > self.board[C.BRONZONG] else 400)
        if x == C.BRONZOR: return base + (3000 if self.board[C.BRONZOR] + self.board[C.BRONZONG] < 2 else 200)
        if x == C.PSYCHIC: return base + (3000 if self.hand_psychic < 2 else 400)
        if x == C.CRUSTLE: return base + (2500 if self.board[C.DWEBBLE] > self.board[C.CRUSTLE] else 200)
        if x in (C.POFFIN, C.ULTRA, C.PAD): return base + 1100
        return base + 300

    def score_play(self, o):
        c = get(self.obs, AreaType.HAND, o.index, self.me_i)
        if c is None: return 0
        d, x = data(c), cid(c)
        if d and d.cardType == CardType.POKEMON:
            return 20000 + self.score_card(type('O', (), {'type':OptionType.CARD,'playerIndex':self.me_i,'area':AreaType.HAND,'index':o.index})())
        if x == C.POFFIN: return 24000 if self.board[C.DWEBBLE] < 1 else 600
        if x in (C.ULTRA, C.PAD): return 23000 if self.board[C.BRONZOR] + self.board[C.BRONZONG] < 2 or self.hand[C.BRONZONG] == 0 else 4000
        if x == C.STRETCHER: return 18000 if self.discard[C.BRONZONG] + self.discard[C.BRONZOR] else -1
        if x == C.SWITCH: return 25000 if self.should_switch() else -1
        if x == C.SAGE:
            return 25500 if not self.state.supporterPlayed and self.board[C.BRONZOR] > self.board[C.BRONZONG] else -1
        if x == C.HILDA:
            return 24000 if not self.state.supporterPlayed and (self.hand[C.BRONZONG] == 0 or self.hand_psychic == 0) else -1
        if x == C.LILLIE:
            return 21000 if not self.state.supporterPlayed and (self.state.turn <= 3 or len(self.me.hand) <= 4) else -1
        if x == C.BOSS:
            return 24500 if not self.state.supporterPlayed and self.bronzong_ready() and any(cid(p) in (741,742) for i,p in field(self.op) if i>0) else -1
        return 0

    def score_attach(self, o):
        c = get(self.obs, o.area, o.index, self.me_i); p = get(self.obs, o.inPlayArea, o.inPlayIndex, self.me_i)
        if c is None or p is None or cid(c) != C.PSYCHIC: return 0
        if cid(p) == C.BRONZONG: s = 6000 if energy(p) == 0 else -200
        elif cid(p) == C.BRONZOR: s = 5500 if energy(p) == 0 else -200
        elif cid(p) == C.DWEBBLE: s = 2500 if self.board[C.CRUSTLE] == 0 and energy(p) == 0 else -300
        else: s = -500
        return 10000 + s

    def score_evolve(self, o):
        c = get(self.obs,o.area,o.index,self.me_i)
        if c is None:return 0
        return 29000 if cid(c)==C.BRONZONG else 24000 if cid(c)==C.CRUSTLE else 0

    def score_attack(self, o):
        if self.active is None:return 0
        if cid(self.active)==C.BRONZONG:
            return 33000 if o.attackId==C.JAM else 1000
        if cid(self.active)==C.DWEBBLE and o.attackId==C.ASCENSION:return 18000
        return 1500

    def bronzong_ready(self): return any(cid(p)==C.BRONZONG and energy(p)>=1 for _,p in field(self.me))
    def op_has_ex(self): return any(is_ex(p) for _,p in field(self.op))
    def should_switch(self): return self.active is not None and cid(self.active)!=C.BRONZONG and self.bronzong_ready()


def fallback(raw):
    s = raw.get('select') if isinstance(raw,dict) else getattr(raw,'select',None)
    if not s:return my_deck
    opts=getattr(s,'option',None) if not isinstance(s,dict) else s.get('option',[])
    minimum=getattr(s,'minCount',0) if not isinstance(s,dict) else s.get('minCount',0)
    maximum=getattr(s,'maxCount',minimum) if not isinstance(s,dict) else s.get('maxCount',minimum)
    limit=min(max(0,int(maximum or 0)),len(opts or []))
    return list(range(min(max(0,int(minimum or 0)),limit)))

def agent(raw):
    _DIAG['calls'] += 1
    try:
        obs=to_observation_class(raw)
        if obs.select is None:return my_deck
        return Policy(obs).choose()
    except Exception:
        _DIAG['fallback'] += 1
        return fallback(raw)
