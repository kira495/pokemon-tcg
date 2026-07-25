# Extracted from arnabkarmakar__ptcg-evo-opt-v2.py
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
"""Evolutionary self-play optimizer (native Kaggle engine).

Fundamentally different from imitation: directly optimize the agent's evaluation
WEIGHTS by ACTUAL WIN-RATE via self-play, using TRULY-RANDOM (os.urandom-seeded)
Gaussian perturbations (hill-climb / (1+lambda)-ES). Scored by games vs the meta
decks (Alakazam, Lucario, Crustle, w_wall) so we optimize for beating the field.

Runs on the native cabt engine (fast on Kaggle, unlike Mac x86 emulation).
Exports the best weight vector for deployment in the turn-lookahead agent.
"""
import os
import sys
import json
import time
import random

# locate engine: find the dir containing cg/ under /kaggle/input
import glob as _glob
ENG = None
for _cand in _glob.glob("/kaggle/input/**/cg/game.py", recursive=True):
    ENG = os.path.dirname(os.path.dirname(_cand))
    break
if ENG is None:
    print("ENGINE NOT FOUND; /kaggle/input listing:")
    for _p in _glob.glob("/kaggle/input/*"):
        print(" ", _p)
        for _q in _glob.glob(_p + "/*")[:10]:
            print("    ", _q)
    raise SystemExit("no cg engine")
print("ENGINE DIR:", ENG)
sys.path.insert(0, ENG)
from cg.game import battle_start, battle_select, battle_finish  # noqa
from cg.api import (to_observation_class, search_begin, search_step,  # noqa
                    search_end)

DECK_DIR_CANDIDATES = [
    "/kaggle/input/cabt-decks-opt",
    "/kaggle/input/cabt-engine",
    ENG,
]


def find_deck(name):
    import glob as _g
    hits = _g.glob("/kaggle/input/**/" + name, recursive=True)
    return hits[0] if hits else None


def read_deck(name):
    p = find_deck(name)
    with open(p) as f:
        return [int(x) for x in f.read().split("\n") if x.strip()][:60]


# attack damage table
ATTACK_DMG = {}
try:
    p = find_deck("attack_db.json")
    if p:
        for a in json.load(open(p)):
            ATTACK_DMG[a["attackId"]] = (a.get("damage", 0), len(a.get("energies", [])))
except Exception:
    pass


def _dmg(aid):
    v = ATTACK_DMG.get(aid) or ATTACK_DMG.get(str(aid))
    return v if v else (0, 99)


# ---------- parametrized eval ----------
# weight vector W indices:
# 0 our_prize_taken, 1 opp_prize_taken, 2 opp_active_hp, 3 our_active_hp,
# 4 our_active_energy, 5 our_bench_hp, 6 our_bench_energy, 7 our_handcount,
# 8 our_pkmn_count, 9 opp_pkmn_count, 10 deckout_penalty
W_DIM = 11
# Warm-start from the best weights found by the first evo-opt run (score 0.625).
W_DEFAULT = [
    1448.6111929229724, -973.5873711456954, -0.08688908120053689,
    0.18735748297508575, 4.77860652287819, 0.19542213118606977,
    0.5692373413198393, 4.3551685831650095, 0.22956434127092806,
    29.390622397862035, -11933.13940456961,
]


def make_eval(W):
    def ev(O, our_idx):
        cur = O.current
        if cur is None:
            return 0.0
        if cur.result == our_idx:
            return 1e9
        if cur.result == 1 - our_idx:
            return -1e9
        us = cur.players[our_idx]
        op = cur.players[1 - our_idx]
        s = 0.0
        s += (6 - len(us.prize)) * W[0]
        s += (6 - len(op.prize)) * W[1]
        if op.active and op.active[0] is not None:
            s += (op.active[0].hp or 0) * W[2]
        if us.active and us.active[0] is not None:
            s += (us.active[0].hp or 0) * W[3]
            s += len(us.active[0].energies or []) * W[4]
        for b in us.bench or []:
            if b is not None:
                s += (b.hp or 0) * W[5]
                s += len(b.energies or []) * W[6]
        s += us.handCount * W[7]
        uc = (1 if (us.active and us.active[0] is not None) else 0) + \
             sum(1 for b in (us.bench or []) if b is not None)
        oc = (1 if (op.active and op.active[0] is not None) else 0) + \
             sum(1 for b in (op.bench or []) if b is not None)
        s += uc * W[8] + oc * W[9]
        if us.deckCount == 0:
            s += W[10]
        return s
    return ev


# ---------- raw-dict helpers for follow-up selects ----------
def _ot(o):
    if isinstance(o, dict):
        return o.get("type", -1)
    return o if isinstance(o, int) else -1


def _roll_pick(sel):
    opts = sel.option
    n = len(opts)
    mc = sel.maxCount
    if n == 0 or mc <= 0:
        return []
    t = int(sel.type)
    if t == 0:
        by = {}
        for i, o in enumerate(opts):
            by.setdefault(int(o.type), []).append(i)
        for k in (9, 10, 8, 7):
            if k in by:
                return [by[k][0]]
        if 13 in by:
            return [max(by[13], key=lambda i: _dmg(opts[i].attackId)[0])]
        if 14 in by:
            return [by[14][0]]
        return [0]
    if t == 6:
        return [max(range(n), key=lambda i: _dmg(opts[i].attackId)[0]
                    if int(opts[i].type) == 13 else -1)]
    if t == 8:
        return [max(range(n), key=lambda i: opts[i].number or 0)]
    k = max(sel.minCount, min(mc, n))
    return list(range(min(k, n)))


def _det(O, our_idx, pool):
    cur = O.current
    us = cur.players[our_idx]
    op = cur.players[1 - our_idx]
    p = list(pool)
    random.shuffle(p)
    od = p[:us.deckCount]
    opz = p[us.deckCount:us.deckCount + len(us.prize)]
    p2 = list(pool)
    random.shuffle(p2)
    ed = p2[:op.deckCount]
    epz = p2[op.deckCount:op.deckCount + len(op.prize)]
    eh = p2[op.deckCount + len(op.prize):op.deckCount + len(op.prize) + op.handCount]
    ea = []
    if len(op.active or []) > 0 and op.active[0] is None:
        ea = [pool[0]]
    return od, opz, ed, epz, eh, ea


def make_agent(W, deck, budget=0.15):
    ev = make_eval(W)

    def _finish(child, our_idx, deadline):
        st = child
        for _ in range(40):
            if time.time() > deadline:
                return st.observation
            obs = st.observation
            cur = obs.current
            if cur is None or (cur.result is not None and cur.result != -1):
                return obs
            if cur.yourIndex != our_idx:
                return obs
            sel = obs.select
            if sel is None:
                return obs
            try:
                st = search_step(st.searchId, _roll_pick(sel))
            except Exception:
                return obs
        return st.observation

    def agent(obs_dict):
        try:
            sel = obs_dict.get("select")
            if sel is None:
                return deck
            opts = sel.get("option", [])
            mc = sel.get("maxCount", 0)
            if not opts or mc <= 0:
                return []
            st = sel.get("type", 0)
            if st != 0 or mc != 1 or sel.get("minCount", 1) != 1:
                # follow-up: use heuristic raw pick
                by = {}
                for i, o in enumerate(opts):
                    by.setdefault(_ot(o), []).append(i)
                if st == 0:
                    for t in (9, 10, 8, 7, 13, 14):
                        if t in by:
                            return [by[t][0]]
                    return [0]
                k = min(mc, len(opts))
                return list(range(k)) if k > 0 else [0]
            O = to_observation_class(obs_dict)
            our_idx = O.current.yourIndex
            n = len(O.select.option)
            if n <= 1:
                return [0] if n == 1 else []
            deadline = time.time() + budget
            sums = [0.0] * n
            cnts = [0] * n
            dets = 0
            while time.time() < deadline and dets < 12:
                try:
                    root = search_begin(O, *_det(O, our_idx, deck), manual_coin=False)
                except Exception:
                    break
                for opt in range(n):
                    if time.time() >= deadline:
                        break
                    try:
                        child = search_step(root.searchId, [opt])
                    except Exception:
                        continue
                    eo = _finish(child, our_idx, deadline)
                    try:
                        sums[opt] += ev(eo, our_idx)
                        cnts[opt] += 1
                    except Exception:
                        pass
                try:
                    search_end()
                except Exception:
                    pass
                dets += 1
            best = max((i for i in range(n) if cnts[i] > 0),
                       key=lambda i: sums[i] / cnts[i], default=0)
            return [best]
        except Exception:
            return [0]
    return agent


def play(deck0, deck1, ag0, ag1, max_steps=400):
    obs, sd = battle_start(deck0, deck1)
    if obs is None:
        battle_finish()
        return None
    res = None
    for _ in range(max_steps):
        for log in obs.get("logs", []) or []:
            if log.get("type") == 23:
                res = log.get("result")
                break
        if res is not None:
            break
        cur = obs.get("current") or {}
        if cur.get("result") not in (None, -1):
            res = cur.get("result")
            break
        sel = obs.get("select")
        if sel is None:
            break
        yi = cur.get("yourIndex", 0)
        ag = ag0 if yi == 0 else ag1
        try:
            obs = battle_select(ag(obs))
        except Exception:
            break
    battle_finish()
    return res


def evaluate(W, my_deck, opp_decks, opp_agent_maker, games_per=6):
    """Win-rate of turn-lookahead(W)+my_deck vs each opponent deck (seat-balanced)."""
    A = make_agent(W, my_deck)
    w = g = 0
    for od in opp_decks:
        B = opp_agent_maker(od)
        for k in range(games_per):
            if k % 2 == 0:
                r = play(my_deck, od, A, B)
                a_idx = 0
            else:
                r = play(od, my_deck, B, A)
                a_idx = 1
            if r is None:
                continue
            g += 1
            if r == a_idx:
                w += 1
    return w / g if g else 0.0


def main():
    random.seed(int.from_bytes(os.urandom(8), "little"))
    my_deck = read_deck("deck_water.csv")
    opp_names = ["deck_alakazam.csv", "deck_lucario_meta.csv",
                 "deck_crustle.csv", "deck_w_wall.csv"]
    opp_decks = [read_deck(n) for n in opp_names]

    # opponent = simple heuristic pilot on each meta deck (fast baseline field)
    def opp_maker(od):
        return make_agent(W_DEFAULT, od, budget=0.05)

    best_W = list(W_DEFAULT)
    best_score = evaluate(best_W, my_deck, opp_decks, opp_maker, games_per=8)
    print(f"baseline W score: {best_score:.3f}", flush=True)

    sigma = 0.5  # relative perturbation scale
    deadline = time.time() + 60 * 60 * 11  # up to 11h (Kaggle limit ~12h)
    it = 0
    no_improve = 0
    while time.time() < deadline and it < 300 and no_improve < 80:
        it += 1
        # TRULY RANDOM perturbation
        random.seed(int.from_bytes(os.urandom(8), "little"))
        cand = []
        for wv in best_W:
            mag = abs(wv) if wv != 0 else 50.0
            cand.append(wv + random.gauss(0, sigma) * mag)
        sc = evaluate(cand, my_deck, opp_decks, opp_maker, games_per=8)
        tag = ""
        if sc > best_score:
            best_score = sc
            best_W = cand
            no_improve = 0
            tag = "  <-- IMPROVED"
            json.dump({"W": best_W, "score": best_score, "iter": it, "source": "warm-start v2"},
                      open("/kaggle/working/best_weights.json", "w"))
        else:
            no_improve += 1
            if no_improve % 40 == 0:
                sigma = max(0.05, sigma * 0.7)  # shrink search radius if stalled
        print(f"iter {it}: cand {sc:.3f} best {best_score:.3f} sigma {sigma:.2f} no_improve {no_improve}{tag}", flush=True)
    json.dump({"W": best_W, "score": best_score, "iters": it, "source": "warm-start v2"},
              open("/kaggle/working/best_weights.json", "w"))
    print("FINAL best score:", best_score, flush=True)
    print("W:", best_W, flush=True)


if __name__ == "__main__":
    main()
