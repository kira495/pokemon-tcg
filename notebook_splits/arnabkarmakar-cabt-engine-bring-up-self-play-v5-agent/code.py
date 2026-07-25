# Extracted from arnabkarmakar__cabt-engine-bring-up-self-play-v5-agent.py
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# Cell 1: Environment setup - copy cg/ engine from mounted competition input
# NOTE: kaggle-environments NOT needed. cg/ package loads libcg.so via ctypes directly.
import os
import sys
import shutil
import glob

# Competition data is auto-mounted at /kaggle/input/<comp-slug>/ when
# competition_sources is set in kernel-metadata.json
print("=== /kaggle/input full tree ===")
for root, dirs, files in os.walk("/kaggle/input"):
    print("DIR:", root)
    for fn in files:
        print("   FILE:", os.path.join(root, fn))

# Find cg dir anywhere under /kaggle/input
cg_src_candidates = glob.glob("/kaggle/input/**/cg", recursive=True)
print("\ncg dir candidates:", cg_src_candidates)
INPUT_ROOT = "/kaggle/input"

if cg_src_candidates:
    cg_src = cg_src_candidates[0]
    if os.path.exists("cg"):
        shutil.rmtree("cg")
    shutil.copytree(cg_src, "cg")
    print(f"Copied cg/ from {cg_src}")
else:
    raise FileNotFoundError("cg/ package not found in competition mount")

# Locate deck.csv + EN_Card_Data.csv
for pat, dst in [("**/deck.csv", "deck.csv"), ("**/EN_Card_Data.csv", "EN_Card_Data.csv")]:
    hits = glob.glob(os.path.join(INPUT_ROOT, pat), recursive=True)
    if hits:
        shutil.copy(hits[0], dst)
        print(f"Copied {dst} from {hits[0]}")
    else:
        print(f"WARN: {dst} not found")

print("\nFiles in cwd:", sorted(os.listdir(".")))
print("cg/ exists:", os.path.exists("cg/__init__.py"))
print("libcg.so exists:", os.path.exists("cg/libcg.so"))

# Cell 2: Test engine load
import sys
sys.path.insert(0, '.')

try:
    from cg.api import Observation, to_observation_class, all_card_data, all_attack
    from cg.game import battle_start, battle_select, battle_finish
    print("cg engine LOADED successfully")
    
    # Test all_card_data
    cards = all_card_data()
    print(f"Total cards: {len(cards)}")
    print(f"First card: {cards[0].name} (ID={cards[0].cardId})")
    
    # Test all_attack
    attacks = all_attack()
    print(f"Total attacks: {len(attacks)}")
    
except Exception as e:
    print(f"ERROR loading cg: {e}")
    import traceback
    traceback.print_exc()

# Cell 3: Self-play harness - random agent vs random agent
import random

def read_deck_csv():
    with open("deck.csv", "r") as f:
        return [int(line.strip()) for line in f if line.strip()]

def random_agent(obs_dict):
    """Official sample random agent"""
    from cg.api import Observation, to_observation_class
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return read_deck_csv()
    n = len(obs.select.option)
    k = obs.select.maxCount
    return random.sample(range(n), k)

def run_game(agent0, agent1, deck0=None, deck1=None, verbose=False):
    """Run one game, return winner (0, 1, or 2 for draw)"""
    if deck0 is None:
        deck0 = read_deck_csv()
    if deck1 is None:
        deck1 = read_deck_csv()
    
    obs, start_data = battle_start(deck0, deck1)
    if obs is None:
        print(f"Game init failed: player={start_data.errorPlayer}, type={start_data.errorType}")
        return None
    
    turn = 0
    max_turns = 1000
    
    while turn < max_turns:
        turn += 1
        # Check for game end in logs
        for log in obs.get("logs", []):
            if log.get("type") == 23:  # RESULT
                result = log.get("result", -1)
                if verbose:
                    print(f"Game ended: result={result}, reason={log.get('reason')}")
                battle_finish()
                return result
        
        # Determine whose turn
        current = obs.get("current")
        if current:
            your_index = current.get("yourIndex", 0)
        else:
            your_index = 0
        
        # Call agent
        agent = agent0 if your_index == 0 else agent1
        try:
            action = agent(obs)
        except Exception as e:
            print(f"Agent error on turn {turn}: {e}")
            battle_finish()
            return None
        
        # Advance game
        try:
            obs = battle_select(action)
        except Exception as e:
            print(f"battle_select error on turn {turn}: {e}, action={action}")
            battle_finish()
            return None
    
    print(f"Game hit max turns ({max_turns})")
    battle_finish()
    return 2

# Test: random vs random
print("Testing random vs random...")
winner = run_game(random_agent, random_agent, verbose=True)
print(f"Winner: {winner}")

# Cell 4: Batch self-play harness with statistics
import math
from collections import Counter

def wilson_ci(wins, total, z=1.96):
    """Wilson score interval for win rate"""
    if total == 0:
        return 0.0, 0.0, 0.0
    p = wins / total
    n = total
    denom = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denom
    margin = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return p, max(0, centre - margin), min(1, centre + margin)

def benchmark(agent_a, agent_b, n_games=100, deck_a=None, deck_b=None):
    """Run N games, return win rate with CI"""
    results = Counter()
    for i in range(n_games):
        winner = run_game(agent_a, agent_b, deck_a, deck_b)
        if winner is not None:
            results[winner] += 1
        if (i+1) % 10 == 0:
            print(f"  {i+1}/{n_games} done")
    
    total = sum(results.values())
    wins_a = results.get(0, 0)
    wins_b = results.get(1, 0)
    draws = results.get(2, 0)
    
    p, lo, hi = wilson_ci(wins_a, total)
    print(f"\nResults over {total} games:")
    print(f"  Agent A wins: {wins_a} ({wins_a/total*100:.1f}%)")
    print(f"  Agent B wins: {wins_b} ({wins_b/total*100:.1f}%)")
    print(f"  Draws: {draws} ({draws/total*100:.1f}%)")
    print(f"  Win rate CI (95%): [{lo*100:.1f}%, {hi*100:.1f}%]")
    return results

print("Self-play harness ready")

# Cell 5: Load card data + build card knowledge base
import csv

def load_card_data_csv():
    """Load EN_Card_Data.csv (raw reference). Real headers: 'Card ID','Card Name','HP','Type',..."""
    cards = {}
    try:
        with open("EN_Card_Data.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    cid = int(row.get("Card ID", 0) or 0)
                except ValueError:
                    continue
                if cid:
                    cards[cid] = row
    except FileNotFoundError:
        print("WARN: EN_Card_Data.csv missing, skipping CSV ref")
    return cards

csv_db = load_card_data_csv()
print(f"CSV ref loaded: {len(csv_db)} cards")

# PRIMARY card KB from engine all_card_data() -> structured CardData (hp, ex, attacks, weakness...)
card_data_list = all_card_data()
card_db = {c.cardId: c for c in card_data_list}
print(f"Engine card KB: {len(card_db)} cards")

# Attack lookup from engine
attack_db = {a.attackId: a for a in all_attack()}
print(f"Engine attack KB: {len(attack_db)} attacks")

# Sample
for c in card_data_list[:5]:
    print(f"  ID {c.cardId}: {c.name} | type={c.cardType} | HP={c.hp} | basic={c.basic} ex={c.ex} | attacks={c.attacks}")

print("Card KB ready")

# Cell 6: v5 Agent - dispatch on SelectType (correct axis), heuristic eval
from cg.api import (
    SelectType, SelectContext, OptionType
)

def v5_agent(obs_dict):
    """Heuristic agent. Dispatch on select.TYPE (11 vals), refine with context.
    Action = list of indices into select.option, length in [minCount, maxCount].
    """
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return read_deck_csv()

    sel = obs.select
    opts = sel.option
    st = sel.type
    ctx = sel.context
    lo, hi = sel.minCount, sel.maxCount

    if not opts:
        return []

    # ---- MAIN: choose an action this turn ----
    if st == SelectType.MAIN:
        return [choose_main(opts, obs.current)]

    # ---- ATTACK: pick highest expected damage ----
    if st == SelectType.ATTACK:
        return [pick_best_attack(opts)]

    # ---- EVOLVE: always evolve (board development) ----
    if st == SelectType.EVOLVE:
        return [0]

    # ---- YES/NO: context decides ----
    if st == SelectType.YES_NO:
        return [decide_yes_no(opts, ctx)]

    # ---- ENERGY attach: attach toward attacker (first valid) ----
    if st == SelectType.ENERGY:
        n = hi if hi > 0 else 1
        return list(range(min(n, len(opts))))

    # ---- COUNT: take the max allowed (usually draw more = better) ----
    if st == SelectType.COUNT:
        return [pick_count(opts, ctx)]

    # ---- CARD / ATTACHED_CARD / etc: context-aware card pick ----
    if st in (SelectType.CARD, SelectType.ATTACHED_CARD,
              SelectType.CARD_OR_ATTACHED_CARD):
        return choose_cards(opts, ctx, lo, hi)

    # ---- SKILL order / SPECIAL_CONDITION: take minimum required ----
    n = max(lo, 1) if lo > 0 else (1 if hi >= 1 else 0)
    return list(range(min(n, len(opts))))


def decide_yes_no(opts, ctx):
    """Return index of YES (type 1) or NO (type 2) based on context."""
    yes_i = next((i for i, o in enumerate(opts) if o.type == OptionType.YES), 0)
    no_i = next((i for i, o in enumerate(opts) if o.type == OptionType.NO), 0)
    # Go first; redraw on mulligan; activate beneficial effects; heads on coin
    if ctx == SelectContext.IS_FIRST:
        return yes_i
    if ctx == SelectContext.MULLIGAN:
        return no_i        # keep hand by default (redraw can thin/shuffle away)
    if ctx in (SelectContext.ACTIVATE, SelectContext.FIRST_EFFECT,
               SelectContext.COIN_HEAD):
        return yes_i
    return yes_i


def pick_count(opts, ctx):
    """Pick a NUMBER option. Maximise draws; minimise self-damage counters."""
    nums = [(i, (o.number if o.number is not None else 0)) for i, o in enumerate(opts)]
    if ctx in (SelectContext.DAMAGE_COUNTER_COUNT,):
        return min(nums, key=lambda x: x[1])[0]   # fewest counters on self
    return max(nums, key=lambda x: x[1])[0]       # most draws otherwise


def choose_cards(opts, ctx, lo, hi):
    """Generic card selection refined by context."""
    n = lo if lo > 0 else 1
    n = min(n, len(opts))
    # Setup: put strongest basic active, fill bench
    if ctx == SelectContext.SETUP_ACTIVE_POKEMON:
        return [pick_highest_hp(opts)]
    if ctx == SelectContext.SETUP_BENCH_POKEMON:
        return list(range(min(hi, len(opts))))
    # Discard: dump lowest-value cards
    if ctx in (SelectContext.DISCARD, SelectContext.TO_DECK,
               SelectContext.TO_DECK_BOTTOM):
        ranked = sorted(range(len(opts)), key=lambda i: card_value(opts[i]))
        return ranked[:n]
    # Search to hand / draw: grab highest-value cards
    if ctx in (SelectContext.TO_HAND, SelectContext.TO_FIELD):
        ranked = sorted(range(len(opts)), key=lambda i: -card_value(opts[i]))
        return ranked[:n]
    return list(range(n))


def card_value(opt):
    """Rough static value of a card option (higher = keep/take)."""
    if not opt.cardId:
        return 0
    c = card_db.get(opt.cardId)
    if not c:
        return 0
    v = c.hp
    if c.ex:
        v += 50
    if getattr(c, "megaEx", False):
        v += 80
    return v


def pick_highest_hp(opts):
    best, best_hp = 0, -1
    for i, o in enumerate(opts):
        c = card_db.get(o.cardId) if o.cardId else None
        hp = c.hp if c else 0
        if hp > best_hp:
            best_hp, best = hp, i
    return best


def pick_best_attack(opts):
    """Highest-damage legal attack."""
    best, best_dmg = 0, -1
    for i, o in enumerate(opts):
        if o.attackId:
            atk = attack_db.get(o.attackId)
            dmg = atk.damage if atk else 0
            if dmg > best_dmg:
                best_dmg, best = dmg, i
    return best


def choose_main(opts, state):
    """MAIN is called repeatedly within a turn until ATTACK or END is chosen.
    Strategy: develop the board FULLY before attacking.
      1. EVOLVE (free, strengthens board)
      2. ABILITY (free value)
      3. ATTACH energy (build toward attack) - once/turn, engine enforces
      4. PLAY cards (supporters/items/bench pokemon)
      5. RETREAT only if active is stuck/weak (skip by default - costs energy)
      6. ATTACK with highest damage (only when no dev left)
      7. END
    Attacking ends the turn, so it MUST be last resort each MAIN cycle.
    """
    by_type = {}
    for i, o in enumerate(opts):
        by_type.setdefault(o.type, []).append(i)

    # 1-4: development actions, in priority order (do these before attacking)
    for t in (OptionType.EVOLVE, OptionType.ABILITY,
              OptionType.ATTACH, OptionType.PLAY):
        if t in by_type:
            return by_type[t][0]

    # 5: ATTACK - only reached when no development remains this MAIN cycle.
    if OptionType.ATTACK in by_type:
        atk_idxs = by_type[OptionType.ATTACK]
        best_i, best_dmg = atk_idxs[0], -1
        for i in atk_idxs:
            atk = attack_db.get(opts[i].attackId)
            d = atk.damage if atk else 0
            if d > best_dmg:
                best_dmg, best_i = d, i
        # Attack even at 0 dmg if it's the only progress option (some attacks have effects)
        return best_i

    # 6: END if nothing else
    if OptionType.END in by_type:
        return by_type[OptionType.END][0]

    # 7: fallback (RETREAT or unknown) - take first
    return 0

print("v5 agent defined")

# Cell 7: Benchmark v5 vs random
print("="*60)
print("BENCHMARK: v5 heuristic vs random")
print("="*60)
results = benchmark(v5_agent, random_agent, n_games=100)

print("\n" + "="*60)
print("BENCHMARK: random vs v5")
print("="*60)
results2 = benchmark(random_agent, v5_agent, n_games=100)

# Cell 8: Save results + card KB for download
import json
from dataclasses import asdict

with open("card_db.json", "w") as f:
    json.dump({k: asdict(v) for k, v in card_db.items()}, f)
print("Saved card_db.json")

with open("attack_db.json", "w") as f:
    json.dump({k: asdict(v) for k, v in attack_db.items()}, f)
print("Saved attack_db.json")

print("\n=== NOTEBOOK COMPLETE ===")
print("Outputs: card_db.json, attack_db.json")


# Cell 9: TRACE agent - run one game and log all select types/contexts
print("="*60)
print("TRACE: logging all select types/contexts in one game")
print("="*60)

import random

def trace_agent(obs_dict):
    """Agent that logs every select, then plays randomly."""
    select = obs_dict.get("select")
    if select is None:
        with open("deck.csv", "r") as f:
            return [int(line.strip()) for line in f if line.strip()]
    
    options = select.get("option", [])
    max_count = select.get("maxCount", 0)
    min_count = select.get("minCount", 0)
    sel_type = select.get("type", -1)
    context = select.get("context", -1)
    
    print(f"SELECT type={sel_type} context={context} min={min_count} max={max_count} n_opts={len(options)}")
    if options and len(options) > 0:
        opt_types = []
        for o in options[:5]:
            if isinstance(o, dict):
                opt_types.append(o.get('type', '?'))
            else:
                opt_types.append(str(o)[:20])
        print(f"  options[0:5] types={opt_types}")
    
    if not options or max_count <= 0:
        print("  -> empty return")
        return []
    
    k = min(max_count, len(options))
    action = random.sample(range(len(options)), k)
    print(f"  -> action={action}")
    return action

# Run one game with trace agent
obs, start_data = battle_start(read_deck_csv(), read_deck_csv())
if obs is None:
    print(f"Game init failed: {start_data}")
else:
    for turn in range(200):
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                print(f"\nGame ended: result={log.get('result')}, reason={log.get('reason')}")
                battle_finish()
                break
        else:
            current = obs.get("current", {})
            your_index = current.get("yourIndex", 0)
            action = trace_agent(obs)
            try:
                obs = battle_select(action)
            except Exception as e:
                print(f"\nERROR on turn {turn}: {e}")
                print(f"Last action: {action}")
                battle_finish()
                break
            continue
        break
    else:
        print("\nGame hit max turns")
        battle_finish()

print("\n=== TRACE COMPLETE ===")


# Cell 9: VERIFY the actual submission main.py (not notebook agent)
print("="*60)
print("VERIFY submission_v6/main.py as the real agent")
print("="*60)
import importlib.util, urllib.request, os

# Pull submission main.py + deck.csv from the cabt-engine dataset (we add it there)
sub_main = "/kaggle/input/cabt-engine/submission_main.py"
sub_deck = "/kaggle/input/cabt-engine/submission_deck.csv"

if os.path.exists(sub_main):
    # deck.csv must be findable by read_deck_csv() -> copy to cwd
    import shutil
    shutil.copy(sub_deck, "deck.csv")
    spec = importlib.util.spec_from_file_location("sub_main", sub_main)
    sub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub)
    print("submission agent imported OK")
    # sanity: deck load
    dk = sub.read_deck_csv()
    print(f"deck loaded: {len(dk)} cards, first={dk[0]}")
    # benchmark submission.agent vs random
    print("\nBENCHMARK: submission.agent vs random (100 games)")
    r = benchmark(sub.agent, random_agent, n_games=100)
    print("\nBENCHMARK: random vs submission.agent (100 games)")
    r2 = benchmark(random_agent, sub.agent, n_games=100)
else:
    print("submission main.py not found in dataset; skipping verify")


# Cell 10: DIAGNOSE board-dev heuristic illegal-action crash
print("="*60)
print("DIAGNOSE: board-dev MAIN heuristic - capture failing select")
print("="*60)

def _opt_type_d(o):
    if isinstance(o, dict):
        return o.get('type', -1)
    if isinstance(o, int):
        return o
    return -1

def _choose_main_d(options):
    by_type = {}
    for i, o in enumerate(options):
        t = _opt_type_d(o)
        by_type.setdefault(t, []).append(i)
    for t in (8, 7):   # ATTACH, PLAY
        if t in by_type:
            return by_type[t][0]
    if 13 in by_type:  # ATTACK
        return by_type[13][0]
    if 14 in by_type:  # END
        return by_type[14][0]
    return 0

def first_agent_d(obs_dict):
    if obs_dict.get("select") is None:
        return read_deck_csv()
    return list(range(obs_dict["select"].get("maxCount", 0)))

def boarddev_agent(obs_dict):
    select = obs_dict.get("select")
    if select is None:
        return read_deck_csv()
    options = select.get("option", [])
    max_count = select.get("maxCount", 0)
    if not options or max_count <= 0:
        return []
    sel_type = select.get("type", 0)
    if sel_type == 0:   # MAIN
        return [_choose_main_d(options)]
    if sel_type == 6:   # ATTACK
        for i, o in enumerate(options):
            if _opt_type_d(o) == 13:
                return [i]
        return [0]
    return random.sample(list(range(len(options))), max_count)

# Run games manually with FULL exception capture on battle_select
import json as _json, time as _time
def play(agent0, agent1, g):
    obs, sd = battle_start(read_deck_csv(), read_deck_csv())
    if obs is None:
        return ("init_fail", 0, 0.0, None)
    steps = 0
    t_p0 = 0.0
    last = None
    for turn in range(12000):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                ended = True
                break
        if ended:
            battle_finish()
            return ("ok", steps, t_p0, None)
        cur = obs.get("current") or {}
        yi = cur.get("yourIndex", 0)
        ag = agent0 if yi == 0 else agent1
        t0 = _time.time()
        action = ag(obs)
        if yi == 0:
            t_p0 += _time.time() - t0
        last = (obs.get("select", {}), action, yi, turn)
        steps += 1
        try:
            obs = battle_select(action)
        except Exception as e:
            sel = last[0]
            battle_finish()
            return ("crash", steps, t_p0, (type(e).__name__, str(e), action,
                    sel.get('type'), sel.get('context'), sel.get('maxCount'),
                    [_opt_type_d(o) for o in sel.get('option', [])]))
    battle_finish()
    return ("maxsteps", steps, t_p0, None)

scenarios = [
    ("boarddev(p0) vs random(p1)", boarddev_agent, random_agent),
    ("random(p0) vs boarddev(p1)", random_agent, boarddev_agent),
    ("boarddev vs boarddev (mirror)", boarddev_agent, boarddev_agent),
    ("boarddev(p0) vs first(p1)", boarddev_agent, first_agent_d),
    ("first(p0) vs boarddev(p1)", first_agent_d, boarddev_agent),
]
for name, a0, a1 in scenarios:
    crashes = maxsteps = 0
    tot_steps = 0
    max_t = 0.0
    crash_info = None
    N = 40
    for g in range(N):
        res, steps, tp0, info = play(a0, a1, g)
        tot_steps += steps
        max_t = max(max_t, tp0)
        if res == "crash":
            crashes += 1
            if crash_info is None:
                crash_info = info
        elif res == "maxsteps":
            maxsteps += 1
    print(f"\n[{name}] over {N} games: crashes={crashes} maxsteps={maxsteps} "
          f"avg_steps={tot_steps/N:.0f} max_p0_time={max_t:.3f}s")
    if crash_info:
        print(f"    FIRST CRASH: {crash_info[0]}: {crash_info[1]} | action={crash_info[2]} "
              f"sel.type={crash_info[3]} ctx={crash_info[4]} max={crash_info[5]} "
              f"opt_types={crash_info[6]}")

print(f"\n=== DIAGNOSE COMPLETE ===")


# Cell 11: Attack option logger
print("="*60)
print("ATTACK LOGGER: collecting attack select structures")
print("="*60)

import json, random

attack_log = []

def logging_agent(obs_dict):
    select = obs_dict.get("select")
    if select is None:
        return read_deck_csv()
    options = select.get("option", [])
    max_count = select.get("maxCount", 0)
    if not options or max_count <= 0:
        return []
    
    sel_type = select.get("type", -1)
    
    # Log ALL select types to understand the distribution
    if True:  # Log all selects
        current = obs_dict.get("current", {})
        players = current.get("players", [])
        your_idx = current.get("yourIndex", 0)
        active = players[your_idx].get("active", []) if your_idx < len(players) else []
        active_id = active[0].get("id") if active and isinstance(active[0], dict) else None
        
        opts_summary = []
        for i, o in enumerate(options):
            if isinstance(o, dict):
                opts_summary.append({
                    "idx": i,
                    "type": o.get("type"),
                    "attackId": o.get("attackId"),
                    "cardId": o.get("cardId"),
                })
            else:
                opts_summary.append({"idx": i, "raw": o})
        
        attack_log.append({
            "sel_type": sel_type,
            "context": select.get("context"),
            "active_id": active_id,
            "options": opts_summary[:5],  # First 5 options only
            "n_options": len(options)
        })
    
    return random.sample(list(range(len(options))), max_count)

# Attack-first agent to actually reach attack selects
def attack_first_agent(obs_dict):
    select = obs_dict.get("select")
    if select is None:
        return read_deck_csv()
    options = select.get("option", [])
    max_count = select.get("maxCount", 0)
    if not options or max_count <= 0:
        return []
    sel_type = select.get("type", 0)
    if sel_type == 0:  # MAIN
        for i, o in enumerate(options):
            if isinstance(o, dict) and o.get("type") == 13:
                return [i]
        for i, o in enumerate(options):
            if isinstance(o, dict) and o.get("type") == 14:
                return [i]
        return [0]
    if sel_type == 6:  # ATTACK
        for i, o in enumerate(options):
            if isinstance(o, dict) and o.get("type") == 13:
                return [i]
        return [0]
    return random.sample(list(range(len(options))), max_count)

# Run 20 games, collect attack logs
for g in range(20):
    obs, sd = battle_start(read_deck_csv(), read_deck_csv())
    if obs is None:
        continue
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                ended = True
                break
        if ended:
            battle_finish()
            break
        current = obs.get("current") or {}
        yi = current.get("yourIndex", 0)
        ag = logging_agent if yi == 0 else attack_first_agent
        action = ag(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            break
    else:
        battle_finish()

print(f"Collected {len(attack_log)} attack selects")
with open("attack_log.json", "w") as f:
    json.dump(attack_log, f, indent=2)
print("Saved to attack_log.json")

print(f"Collected {len(attack_log)} selects")

# Print distribution of select types
from collections import Counter
sel_types = Counter(e['sel_type'] for e in attack_log)
print("\nSelect type distribution:")
for st, cnt in sorted(sel_types.items()):
    print(f"  type={st}: {cnt} occurrences")

# Show a few type 6 (ATTACK) selects if any
type6 = [e for e in attack_log if e['sel_type'] == 6]
print(f"\nATTACK selects (type 6): {len(type6)}")
for e in type6[:5]:
    print(f"  Active ID: {e['active_id']}, n_options: {e['n_options']}")
    for opt in e['options']:
        print(f"    {opt}")

# Build attack mapping from collected data
attack_pairs = set()
for e in attack_log:
    if e['sel_type'] == 0:
        for opt in e['options']:
            if opt.get('type') == 13 and opt.get('attackId') is not None:
                attack_pairs.add((e['active_id'], opt['attackId']))

print(f"\nUnique (active_id, attackId) pairs: {len(attack_pairs)}")
for pair in sorted(attack_pairs):
    print(f"  Pokemon {pair[0]} -> attackId {pair[1]}")

# Load card_db and try to match
import json, csv, re

def parse_damage(dmg_str):
    if not dmg_str or dmg_str == 'n/a':
        return 0
    m = re.search(r'(\d+)', dmg_str)
    return int(m.group(1)) if m else 0

# Build card_db from CSV (available in dataset)
cards = {}
try:
    with open('/kaggle/input/cabt-engine/EN_Card_Data.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = int(row['Card ID'])
            if cid not in cards:
                hp = row['HP']
                cards[cid] = {
                    'id': cid,
                    'name': row['Card Name'],
                    'stage': row['Stage (Pokémon)/Type (Energy and Trainer)'],
                    'hp': int(hp) if hp != 'n/a' and hp.isdigit() else None,
                    'type': row['Type'],
                    'moves': []
                }
            if row['Move Name'] and row['Move Name'] != 'n/a':
                cards[cid]['moves'].append({
                    'name': row['Move Name'],
                    'cost': row['Cost'],
                    'damage': parse_damage(row['Damage']),
                })
    print(f"Built card_db with {len(cards)} cards")
except Exception as e:
    print(f"Failed to build card_db: {e}")
    cards = {}

print("\nMatching with card database:")
for pokemon_id, attack_id in sorted(attack_pairs):
    card = cards.get(pokemon_id)
    if card:
        moves = card.get('moves', [])
        print(f"  Pokemon {pokemon_id} ({card['name']}): {len(moves)} moves")
        for m in moves:
            print(f"    {m['name']}: dmg={m['damage']}, cost={m['cost']}")
    else:
        print(f"  Pokemon {pokemon_id}: NOT FOUND in card_db")


# Cell 12: Benchmark smart attack agent vs simple attack-first
print("="*60)
print("BENCHMARK: smart_attack (highest attackId) vs attack_first")
print("="*60)

# Inline smart attack agent
def smart_attack_agent(obs_dict):
    select = obs_dict.get("select")
    if select is None:
        return read_deck_csv()
    options = select.get("option", [])
    max_count = select.get("maxCount", 0)
    if not options or max_count <= 0:
        return []
    sel_type = select.get("type", 0)
    if sel_type == 0:  # MAIN
        attacks = []
        for i, o in enumerate(options):
            if isinstance(o, dict) and o.get("type") == 13:
                attacks.append((i, o.get("attackId", 0)))
        if attacks:
            attacks.sort(key=lambda x: x[1], reverse=True)
            return [attacks[0][0]]
        for i, o in enumerate(options):
            if isinstance(o, dict) and o.get("type") == 14:
                return [i]
        return [0]
    return random.sample(list(range(len(options))), max_count)

wins = draws = losses = 0
for g in range(100):
    obs, sd = battle_start(read_deck_csv(), read_deck_csv())
    if obs is None:
        continue
    result = None
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                result = log.get("result")
                ended = True
                break
        if ended:
            battle_finish()
            break
        current = obs.get("current") or {}
        yi = current.get("yourIndex", 0)
        ag = smart_attack_agent if yi == 0 else attack_first_agent
        action = ag(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            break
    else:
        battle_finish()
    
    if result == 0:
        wins += 1
    elif result == 1:
        losses += 1
    else:
        draws += 1

print(f"smart_attack vs attack_first: {wins} wins, {draws} draws, {losses} losses")
print(f"Win rate: {wins/(wins+losses+draws)*100:.1f}%")


# Cell 13: Deck benchmark — Lightning vs Water
print("="*60)
print("DECK BENCHMARK: Lightning deck vs Water deck")
print("="*60)

# Read Lightning deck
lightning_deck = []
with open("/kaggle/input/cabt-engine/deck_lightning.csv", "r") as f:
    for line in f:
        line = line.strip()
        if line:
            lightning_deck.append(int(line))

wins = draws = losses = 0
for g in range(50):
    obs, sd = battle_start(lightning_deck, read_deck_csv())
    if obs is None:
        continue
    result = None
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                result = log.get("result")
                ended = True
                break
        if ended:
            battle_finish()
            break
        current = obs.get("current") or {}
        yi = current.get("yourIndex", 0)
        ag = attack_first_agent if yi == 0 else attack_first_agent
        action = ag(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            break
    else:
        battle_finish()
    
    if result == 0:
        wins += 1
    elif result == 1:
        losses += 1
    else:
        draws += 1

print(f"Lightning vs Water: {wins} wins, {draws} draws, {losses} losses")
print(f"Win rate: {wins/(wins+losses+draws)*100:.1f}%")


# Cell 14: Lean Water deck benchmark
print("="*60)
print("DECK BENCHMARK: Leaner Water deck vs Original Water deck")
print("="*60)

leaner_deck = []
with open("/kaggle/input/cabt-engine/deck_water_leaner.csv", "r") as f:
    for line in f:
        line = line.strip()
        if line:
            leaner_deck.append(int(line))

wins = draws = losses = 0
for g in range(50):
    obs, sd = battle_start(leaner_deck, read_deck_csv())
    if obs is None:
        continue
    result = None
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                result = log.get("result")
                ended = True
                break
        if ended:
            battle_finish()
            break
        current = obs.get("current") or {}
        yi = current.get("yourIndex", 0)
        ag = attack_first_agent if yi == 0 else attack_first_agent
        action = ag(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            break
    else:
        battle_finish()
    
    if result == 0:
        wins += 1
    elif result == 1:
        losses += 1
    else:
        draws += 1

print(f"Leaner Water vs Original Water: {wins} wins, {draws} draws, {losses} losses")
print(f"Win rate: {wins/(wins+losses+draws)*100:.1f}%")


# Cell 15: Board-dev vs smart attack-first opponent
print("="*60)
print("BENCHMARK: board-dev vs smart attack-first")
print("="*60)

wins = draws = losses = 0
for g in range(100):
    obs, sd = battle_start(read_deck_csv(), read_deck_csv())
    if obs is None:
        continue
    result = None
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                result = log.get("result")
                ended = True
                break
        if ended:
            battle_finish()
            break
        current = obs.get("current") or {}
        yi = current.get("yourIndex", 0)
        if yi == 0:
            action = boarddev_agent(obs)
        else:
            action = smart_attack_agent(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            break
    else:
        battle_finish()
    
    if result == 0:
        wins += 1
    elif result == 1:
        losses += 1
    else:
        draws += 1

print(f"board-dev vs smart_attack: {wins} wins, {draws} draws, {losses} losses")
print(f"Win rate: {wins/(wins+losses+draws)*100:.1f}%")


# Cell 16: Stress test — 1000 games with board-dev
print("="*60)
print("STRESS TEST: 1000 games board-dev vs random")
print("="*60)

wins = draws = losses = crashes = 0
for g in range(1000):
    obs, sd = battle_start(read_deck_csv(), read_deck_csv())
    if obs is None:
        crashes += 1
        continue
    result = None
    crashed = False
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                result = log.get("result")
                ended = True
                break
        if ended:
            battle_finish()
            break
        current = obs.get("current") or {}
        yi = current.get("yourIndex", 0)
        ag = boarddev_agent if yi == 0 else random_agent
        action = ag(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            crashed = True
            break
    else:
        battle_finish()
    
    if crashed:
        crashes += 1
    elif result == 0:
        wins += 1
    elif result == 1:
        losses += 1
    else:
        draws += 1

print(f"1000 games: {wins} wins, {draws} draws, {losses} losses, {crashes} crashes")
print(f"Win rate: {wins/(wins+losses+draws+crashes)*100:.1f}%")
print(f"Crash rate: {crashes/10:.1f}%")


# Cell 17: Test FULL board-dev (evolve+ability+attach+play) vs random
print("="*60)
print("TEST: Full board-dev (evolve+ability+attach+play) vs random")
print("="*60)

def full_boarddev_agent(obs_dict):
    select = obs_dict.get("select")
    if select is None:
        return read_deck_csv()
    options = select.get("option", [])
    max_count = select.get("maxCount", 0)
    if not options or max_count <= 0:
        return []
    sel_type = select.get("type", 0)
    if sel_type == 0:
        by_type = {}
        for i, o in enumerate(options):
            t = _opt_type_d(o)
            by_type.setdefault(t, []).append(i)
        for t in (9, 10, 8, 7):  # EVOLVE, ABILITY, ATTACH, PLAY
            if t in by_type:
                return [by_type[t][0]]
        if 13 in by_type:
            return [by_type[13][0]]
        if 14 in by_type:
            return [by_type[14][0]]
        return [0]
    if sel_type == 6:
        for i, o in enumerate(options):
            if _opt_type_d(o) == 13:
                return [i]
        return [0]
    return random.sample(list(range(len(options))), max_count)

wins = draws = losses = crashes = 0
for g in range(200):
    obs, sd = battle_start(read_deck_csv(), read_deck_csv())
    if obs is None:
        crashes += 1
        continue
    result = None
    crashed = False
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                result = log.get("result")
                ended = True
                break
        if ended:
            battle_finish()
            break
        current = obs.get("current") or {}
        yi = current.get("yourIndex", 0)
        ag = full_boarddev_agent if yi == 0 else random_agent
        action = ag(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            crashed = True
            break
    else:
        battle_finish()
    
    if crashed:
        crashes += 1
    elif result == 0:
        wins += 1
    elif result == 1:
        losses += 1
    else:
        draws += 1

print(f"200 games: {wins} wins, {draws} draws, {losses} losses, {crashes} crashes")
print(f"Win rate: {wins/(wins+losses+draws+crashes)*100:.1f}%")
print(f"Crash rate: {crashes/10:.1f}%")


# Cell 19: Board-dev vs Board-dev (self-play) to check for crashes
print("="*60)
print("TEST: Board-dev vs Board-dev (self-play)")
print("="*60)

wins = draws = losses = crashes = 0
for g in range(100):
    obs, sd = battle_start(read_deck_csv(), read_deck_csv())
    if obs is None:
        crashes += 1
        continue
    result = None
    crashed = False
    for turn in range(500):
        ended = False
        for log in obs.get("logs", []):
            if log.get("type") == 23:
                result = log.get("result")
                ended = True
                break
        if ended:
            battle_finish()
            break
        action = full_boarddev_agent(obs)
        try:
            obs = battle_select(action)
        except Exception as e:
            battle_finish()
            crashed = True
            break
    else:
        battle_finish()
    
    if crashed:
        crashes += 1
    elif result == 0:
        wins += 1
    elif result == 1:
        losses += 1
    else:
        draws += 1

print(f"Self-play 100 games: {wins} wins, {draws} draws, {losses} losses, {crashes} crashes")
print(f"Crash rate: {crashes/100:.1f}%")
