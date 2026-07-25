# Extracted from takerusq__answering-the-day-1-1-crustle-bot.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
import random, copy
import matplotlib.pyplot as plt

MAX_SUB = 2
POKE, LOAD, BLAST, END = "POKE", "LOAD", "BLAST", "END"
POKE_DMG, BLAST_LOADED, BLAST_BARE = 3, 12, 2

class State:
    def __init__(s, hp, loaded, to_move, sub_left):
        s.hp, s.loaded, s.to_move, s.sub_left = hp, loaded, to_move, sub_left

def new_game(seed):
    r = random.Random(seed)
    return State([r.randint(26,34), r.randint(26,34)], [False,False], r.randint(0,1), MAX_SUB)

def legal_actions(s):
    return [POKE, LOAD, BLAST, END]

def step(s, a, jitter=False, rng=None):
    s = copy.deepcopy(s); me, opp = s.to_move, 1-s.to_move
    j = rng.randint(-1,1) if (jitter and rng) else 0          # tiny noise in real play
    if   a == POKE:  s.hp[opp] -= max(0, POKE_DMG + j); s.sub_left -= 1
    elif a == LOAD:  s.loaded[me] = True;               s.sub_left -= 1
    elif a == BLAST:
        base = BLAST_LOADED if s.loaded[me] else BLAST_BARE
        s.hp[opp] -= max(0, base + j)
        if s.loaded[me]: s.loaded[me] = False
        s.sub_left -= 1
    elif a == END:   s.sub_left = 0
    if s.sub_left <= 0 and s.hp[opp] > 0:                      # turn passes
        s.to_move, s.sub_left = opp, MAX_SUB
    return s

def terminal(s): return s.hp[0] <= 0 or s.hp[1] <= 0
def winner(s):
    if s.hp[1] <= 0 and s.hp[0] > 0: return 0
    if s.hp[0] <= 0 and s.hp[1] > 0: return 1
    if terminal(s): return -1
    return None

# %% [notebook cell 6]
def immediate_dmg(s, a):
    opp = 1 - s.to_move
    return s.hp[opp] - step(s, a).hp[opp]

def greedy_agent(s, rng=None):                 # static: maximise immediate damage
    return max(legal_actions(s), key=lambda a: immediate_dmg(s, a))

def rollout_agent(s, rng=None):                # simulate to end of turn, then evaluate
    me = s.to_move
    value = lambda st: -st.hp[1 - me]          # less opponent HP = better
    best, best_v = END, -1e9
    for a in legal_actions(s):
        ns = step(s, a)
        while ns.to_move == me and not terminal(ns):           # finish the turn
            ns = step(ns, max(legal_actions(ns), key=lambda x: immediate_dmg(ns, x)))
        v = value(ns)
        if v > best_v:
            best_v, best = v, a
    return best

# %% [notebook cell 8]
s = new_game(123); s.to_move = 0
for name, ag in [("greedy ", greedy_agent), ("rollout", rollout_agent)]:
    st, seq = copy.deepcopy(s), []
    while st.to_move == 0 and not terminal(st) and len(seq) < MAX_SUB:
        a = ag(st); seq.append(a); st = step(st, a)
        if a == END: break
    print(f"{name}: {seq}   opponent HP {s.hp[1]} -> {st.hp[1]}")

# %% [notebook cell 11]
def play(a0, a1, seed):
    s = new_game(seed); rng = random.Random(seed*7+1); ags = [a0, a1]
    for _ in range(2000):
        if terminal(s): break
        s = step(s, ags[s.to_move](s), jitter=True, rng=rng)
    return winner(s)

def winrate(a0, a1, n):
    w = [0,0,0]
    for g in range(n):
        r = play(a0, a1, g); w[0 if r==0 else (1 if r==1 else 2)] += 1
    return w

payoffs = list(range(4, 17)); rates = []
for p in payoffs:
    BLAST_LOADED = p                                   # rebinds the global the game reads
    wa = winrate(rollout_agent, greedy_agent, 150)
    wb = winrate(greedy_agent, rollout_agent, 150)
    rates.append((wa[0] + wb[1]) / 300)
BLAST_LOADED = 12

plt.figure(figsize=(7,4))
plt.axhline(50, ls="--", c="gray", lw=1)
plt.plot(payoffs, [r*100 for r in rates], marker="o")
plt.xlabel("Conditional payoff (BLAST damage when 'loaded')")
plt.ylabel("Lookahead pilot win rate (%)")
plt.title("The bigger a move's context-dependent swing,\nthe more lookahead beats a static heuristic")
plt.annotate("small swing:\nstatic is fine (this is Crustle)", (6, 53), fontsize=8)
plt.ylim(40, 103); plt.grid(alpha=.3); plt.tight_layout(); plt.show()
