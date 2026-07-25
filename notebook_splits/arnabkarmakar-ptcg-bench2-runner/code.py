# Extracted from arnabkarmakar__ptcg-bench2-runner.py
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
"""ptcg-bench2: benchmark two adapted public agents vs the dragapult_mcts anchor.

Questions:
  1. Does archaludon (adapted from masamikobayashi's public notebook) beat the anchor?
  2. Does lucario1084 (makthanithin's 1084.5 baseline) beat the anchor?
  3. How do both do against each other and vs the meta field
     (alakazam / lucario / crustle / w_wall decks piloted by the generic
     turn-lookahead agent, W_DEFAULT, 0.15s budget)?

Seat-balanced: each cell plays n=32 games, 16 per seat (alternating),
battle_finish() between games. Results written to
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

MARKER = os.path.join("lucario1084", "main.py")


def _locate_ds():
    root = "/kaggle/input/ptcg-bench"
    if os.path.exists(os.path.join(root, MARKER)):
        return root
    zips = sorted(glob.glob(os.path.join(root, "**", "*.zip"), recursive=True))
    if zips:
        dst = "/kaggle/working/ptcg-bench-ds"
        os.makedirs(dst, exist_ok=True)
        for z in zips:
            print("extracting", z, flush=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dst)
        if os.path.exists(os.path.join(dst, MARKER)):
            return dst
        for cand in glob.glob(dst + "/**/" + MARKER, recursive=True):
            return os.path.dirname(os.path.dirname(cand))
    for cand in glob.glob("/kaggle/input/**/" + MARKER, recursive=True):
        return os.path.dirname(os.path.dirname(cand))
    print("INPUT TREE:", glob.glob("/kaggle/input/*"), flush=True)
    for p in glob.glob("/kaggle/input/*/*")[:40]:
        print("  ", p, flush=True)
    raise SystemExit("ptcg-bench dataset not found")


DS = _locate_ds()
print("DS:", DS, flush=True)

# ---------------------------------------------------------------- engine ----
# The cg engine is identical across agent dirs; import it once.
sys.path.insert(0, os.path.join(DS, "alakazam_v2"))
from cg.game import battle_start, battle_select, battle_finish  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_deck(path):
    with open(path) as f:
        return [int(x) for x in f.read().split("\n") if x.strip()][:60]


# ----------------------------------------------------------------- agents ---
print("loading agents...", flush=True)
arc = load_module("ptcg_bench2_archaludon", os.path.join(DS, "archaludon", "main.py"))
luc = load_module("ptcg_bench2_lucario1084", os.path.join(DS, "lucario1084", "main.py"))
anc = load_module("ptcg_bench2_anchor", os.path.join(DS, "anchor", "main.py"))
wtr = load_module("ptcg_bench2_water", os.path.join(DS, "water", "main.py"))

AG_ARC = arc.agent
AG_LUC = luc.agent
AG_ANC = anc.agent
DECK_ARC = read_deck(os.path.join(DS, "archaludon", "deck.csv"))
DECK_LUC = read_deck(os.path.join(DS, "lucario1084", "deck.csv"))
DECK_ANC = read_deck(os.path.join(DS, "anchor", "deck.csv"))
print("decks: arc=%d luc=%d anc=%d" % (len(DECK_ARC), len(DECK_LUC), len(DECK_ANC)), flush=True)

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

print("=== head-to-head: archaludon vs anchor (KEY GATE) ===", flush=True)
results.append(run_cell("archaludon", DECK_ARC, wrap(AG_ARC),
                        "anchor", DECK_ANC, wrap(AG_ANC)))

print("=== head-to-head: lucario1084 vs anchor (KEY GATE) ===", flush=True)
results.append(run_cell("lucario1084", DECK_LUC, wrap(AG_LUC),
                        "anchor", DECK_ANC, wrap(AG_ANC)))

print("=== head-to-head: archaludon vs lucario1084 ===", flush=True)
results.append(run_cell("archaludon", DECK_ARC, wrap(AG_ARC),
                        "lucario1084", DECK_LUC, wrap(AG_LUC)))

for mname, mdeck in META_DECKS.items():
    print("=== archaludon vs %s ===" % mname, flush=True)
    results.append(run_cell("archaludon", DECK_ARC, wrap(AG_ARC),
                            mname, mdeck, lambda d=mdeck: meta_pilot(d)))

for mname, mdeck in META_DECKS.items():
    print("=== lucario1084 vs %s ===" % mname, flush=True)
    results.append(run_cell("lucario1084", DECK_LUC, wrap(AG_LUC),
                            mname, mdeck, lambda d=mdeck: meta_pilot(d)))

# ----------------------------------------------------------------- report ---
print("\n================ BENCH2 RESULTS (winrate of row agent) ================", flush=True)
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
