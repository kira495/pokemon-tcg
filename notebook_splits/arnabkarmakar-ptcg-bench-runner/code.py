# Extracted from arnabkarmakar__ptcg-bench-runner.py
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
"""ptcg-bench: rigorous self-play benchmark.

Questions:
  1. Is alakazam_pilot v2 stronger than the dragapult_mcts anchor (head-to-head)?
  2. How do both (and water_evo) do against the meta field
     (alakazam / lucario / crustle / w_wall decks piloted by the generic
     turn-lookahead agent, W_DEFAULT, 0.15s budget)?

Seat-balanced: each cell plays n=32 games, 16 per seat (alternating).
Results printed as a win-rate table and written to
/kaggle/working/bench_results.json.
"""
import os
import sys
import json
import time
import glob
import random
import zipfile
import importlib.util

N_GAMES = 32          # per cell (16 per seat)
META_BUDGET = 0.15    # meta pilot seconds/decision
MAX_STEPS = 400


def _locate_ds():
    root = "/kaggle/input/ptcg-bench"
    if os.path.exists(os.path.join(root, "alakazam_v2", "main.py")):
        return root
    zips = sorted(glob.glob(os.path.join(root, "**", "*.zip"), recursive=True))
    if zips:
        dst = "/kaggle/working/ptcg-bench-ds"
        os.makedirs(dst, exist_ok=True)
        for z in zips:
            print("extracting", z, flush=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dst)
        if os.path.exists(os.path.join(dst, "alakazam_v2", "main.py")):
            return dst
        for cand in glob.glob(dst + "/**/alakazam_v2/main.py", recursive=True):
            return os.path.dirname(os.path.dirname(cand))
    for cand in glob.glob("/kaggle/input/**/alakazam_v2/main.py", recursive=True):
        return os.path.dirname(os.path.dirname(cand))
    print("INPUT TREE:", glob.glob("/kaggle/input/*"), flush=True)
    for p in glob.glob("/kaggle/input/*/*")[:40]:
        print("  ", p, flush=True)
    raise SystemExit("ptcg-bench dataset not found")


DS = _locate_ds()
print("DS:", DS, flush=True)

# ---------------------------------------------------------------- engine ----
# The cg engine is identical across agent dirs; import it once from alakazam_v2.
sys.path.insert(0, os.path.join(DS, "alakazam_v2"))
from cg.game import battle_start, battle_select, battle_finish  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------- agents ---
print("loading agents...", flush=True)
alk = load_module("ptcg_bench_alakazam_v2", os.path.join(DS, "alakazam_v2", "main.py"))
wtr = load_module("ptcg_bench_water", os.path.join(DS, "water", "main.py"))
anc = load_module("ptcg_bench_anchor", os.path.join(DS, "anchor", "main.py"))

AG_ALK = alk.agent
AG_WTR = wtr.agent
AG_ANC = anc.agent
DECK_ALK = list(alk.DECK)
DECK_WTR = list(wtr.deck)
DECK_ANC = list(anc.agent.__self__.deck) if hasattr(anc.agent, "__self__") else None
if DECK_ANC is None:
    # fall back to reading the deck file directly
    with open(os.path.join(DS, "anchor", "deck.csv")) as f:
        DECK_ANC = [int(x) for x in f.read().split("\n") if x.strip()][:60]
print("decks: alk=%d wtr=%d anc=%d" % (len(DECK_ALK), len(DECK_WTR), len(DECK_ANC)), flush=True)


def read_deck(path):
    with open(path) as f:
        return [int(x) for x in f.read().split("\n") if x.strip()][:60]


META_DECKS = {
    "meta_alakazam": read_deck(os.path.join(DS, "decks", "deck_alakazam.csv")),
    "meta_lucario": read_deck(os.path.join(DS, "decks", "deck_lucario_meta.csv")),
    "meta_crustle": read_deck(os.path.join(DS, "decks", "deck_crustle.csv")),
    "meta_w_wall": read_deck(os.path.join(DS, "decks", "deck_w_wall.csv")),
}
# generic turn-lookahead pilot (W_DEFAULT) from the water module
W_DEFAULT = [1000.0, -1000.0, -1.0, 0.3, 25.0, 0.1, 8.0, 3.0, 0.0, 0.0, -5000.0]


def meta_pilot(deck):
    return wtr.make_agent(W_DEFAULT, deck, budget=META_BUDGET)


# ------------------------------------------------------------------ loop ----
def play(deck0, deck1, ag0, ag1, max_steps=MAX_STEPS):
    obs, _ = battle_start(deck0, deck1)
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


def run_cell(name_a, deck_a, make_a, name_b, deck_b, make_b, n=N_GAMES):
    """Seat-balanced match: n games, alternating seats. Returns record."""
    wa = wb = d = none = 0
    t0 = time.time()
    for k in range(n):
        A = make_a()
        B = make_b()
        if k % 2 == 0:
            r = play(deck_a, deck_b, A, B)
            a_idx = 0
        else:
            r = play(deck_b, deck_a, B, A)
            a_idx = 1
        if r is None:
            none += 1
        elif r == a_idx:
            wa += 1
        elif r == 1 - a_idx:
            wb += 1
        else:
            d += 1
        if (k + 1) % 8 == 0:
            print("  %s vs %s: %d/%d games (%.0fs)" %
                  (name_a, name_b, k + 1, n, time.time() - t0), flush=True)
    valid = wa + wb + d
    rec = {
        "a": name_a, "b": name_b, "n": n,
        "wins_a": wa, "wins_b": wb, "draws": d, "invalid": none,
        "winrate_a": (wa / valid) if valid else None,
        "seconds": round(time.time() - t0, 1),
    }
    print("  => %s %.1f%% (%d-%d-%d, n=%d, %.0fs)" %
          (name_a, 100.0 * rec["winrate_a"] if rec["winrate_a"] is not None else float("nan"),
           wa, wb, d, n, rec["seconds"]), flush=True)
    return rec


def wrap(ag):
    return lambda: ag


# ----------------------------------------------------------------- matrix ---
random.seed(int.from_bytes(os.urandom(8), "little"))
results = []
t_start = time.time()

print("=== head-to-head: alakazam_v2 vs anchor ===", flush=True)
results.append(run_cell("alakazam_v2", DECK_ALK, wrap(AG_ALK),
                        "anchor", DECK_ANC, wrap(AG_ANC)))

print("=== water vs anchor (extra context) ===", flush=True)
results.append(run_cell("water", DECK_WTR, wrap(AG_WTR),
                        "anchor", DECK_ANC, wrap(AG_ANC)))

print("=== alakazam_v2 vs water (extra context) ===", flush=True)
results.append(run_cell("alakazam_v2", DECK_ALK, wrap(AG_ALK),
                        "water", DECK_WTR, wrap(AG_WTR)))

for mname, mdeck in META_DECKS.items():
    print("=== alakazam_v2 vs %s ===" % mname, flush=True)
    results.append(run_cell("alakazam_v2", DECK_ALK, wrap(AG_ALK),
                            mname, mdeck, lambda d=mdeck: meta_pilot(d)))

for mname, mdeck in META_DECKS.items():
    print("=== anchor vs %s ===" % mname, flush=True)
    results.append(run_cell("anchor", DECK_ANC, wrap(AG_ANC),
                            mname, mdeck, lambda d=mdeck: meta_pilot(d)))

for mname, mdeck in META_DECKS.items():
    print("=== water vs %s ===" % mname, flush=True)
    results.append(run_cell("water", DECK_WTR, wrap(AG_WTR),
                            mname, mdeck, lambda d=mdeck: meta_pilot(d)))

# ----------------------------------------------------------------- report ---
print("\n================ BENCH RESULTS (winrate of row agent) ================", flush=True)
print("%-14s %-14s %8s %6s %12s %8s" % ("A", "B", "A win%", "n", "W-D-L(A)", "secs"), flush=True)
for r in results:
    wr = "%.1f%%" % (100.0 * r["winrate_a"]) if r["winrate_a"] is not None else "n/a"
    print("%-14s %-14s %8s %6d %4d-%-3d-%-4d %8.0f" %
          (r["a"], r["b"], wr, r["n"], r["wins_a"], r["draws"], r["wins_b"], r["seconds"]),
          flush=True)
print("total wall time: %.0fs" % (time.time() - t_start), flush=True)

out = {
    "config": {"n_games_per_cell": N_GAMES, "seat_balanced": True,
               "meta_pilot": "turn-lookahead W_DEFAULT @ %.2fs" % META_BUDGET},
    "cells": results,
    "total_seconds": round(time.time() - t_start, 1),
}
with open("/kaggle/working/bench_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote /kaggle/working/bench_results.json", flush=True)
