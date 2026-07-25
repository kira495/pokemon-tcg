# Extracted from kazutamizuta__beginner-guide-from-deck-to-first-valid-submiss.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
import os
from pathlib import Path

USE_EXTERNAL_DECK_CSV = False

EXTERNAL_DECK_CANDIDATES = [
    "/kaggle/input/datasets/kiyotah/mega-lucario-ex-deck/deck.csv",
    "/kaggle/input/mega-lucario-ex-deck/deck.csv",
]

HARD_CODED_DECK = [
    673, 673, 674, 674, 675, 675, 676, 676,
    676, 677, 677, 677, 678, 678, 678, 678,
    1102, 1102, 1102, 1102, 1123, 1123, 1141, 1141,
    1141, 1141, 1142, 1142, 1142, 1142, 1152, 1152,
    1152, 1152, 1159, 1182, 1182, 1192, 1192, 1192,
    1192, 1227, 1227, 1227, 1227, 1252, 1252, 6,
    6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6,
]

if USE_EXTERNAL_DECK_CSV:
    deck_path = next((p for p in EXTERNAL_DECK_CANDIDATES if os.path.exists(p)), None)
    if deck_path is None:
        raise FileNotFoundError(
            "No external deck.csv was found. Set USE_EXTERNAL_DECK_CSV = False or add the dataset input."
        )
    with openn(deck_path, "r") as f:
        deck = [int(x) for x in f.read().splitlines() if x.strip()]
    deck_source = deck_path
else:
    deck = HARD_CODED_DECK
    deck_source = "HARD_CODED_DECK"

if len(deck) != 60:
    raise ValueError(f"A deck must contain exactly 60 cards, but got {len(deck)} cards.")

with open("deck.csv", "w") as f:
    for card_id in deck:
        f.write(f"{card_id}\n")

print("Deck source:", deck_source)
print("Deck size:", len(deck))
print("First 10 Card IDs:", deck[:10])
print("deck.csv written to:", Path("deck.csv").resolve())

# %% [notebook cell 5]
with open("deck.csv", "r") as f:
    deck_lines = f.read().splitlines()

print("Number of lines in deck.csv:", len(deck_lines))
print("First 10 lines:")
for line in deck_lines[:10]:
    print(line)

# %% [notebook cell 7]
import sys
sys.path.insert(0, "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg")
sys.path.insert(0, "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission")
from cg import api
from kaggle_environments import make

with open("/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/deck.csv") as f:
    deck = [int(l) for l in f if l.strip()]

# 全observationを記録する
records = []
def probe_agent(obs_dict):
    obs = api.to_observation_class(obs_dict)
    sel = obs.select
    has_current = obs.current is not None
    has_select = sel is not None
    n_opt = len(sel.option) if sel else 0
    records.append((has_current, has_select, n_opt))
    if sel is None or n_opt == 0:
        return []
    return [0]

env = make("cabt", configuration={"decks": [deck, deck]})
env.run([probe_agent, probe_agent])

print("総ステップ数:", len(records))
print("current有り:", sum(1 for r in records if r[0]))
print("select有り:", sum(1 for r in records if r[1]))
print("\n最初の10ステップ (current有, select有, 選択肢数):")
for r in records[:10]:
    print(r)

# 対戦結果
print("\n各プレイヤーの状態:")
for i, agent_state in enumerate(env.state):
    print(f"Player {i}: status={agent_state['status']}, reward={agent_state.get('reward')}")

# %% [notebook cell 12]
# [IPython cell magic] %%writefile main.py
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

# %% [notebook cell 13]
# search_begin が動くか最小テスト
import sys
sys.path.insert(0, "/kaggle/working/cg")
from cg import api
from kaggle_environments import make

with open("/kaggle/working/deck.csv") as f:
    deck = [int(l) for l in f if l.strip()]

# 1ゲーム分のobservationを取得するための簡易エージェント
captured = {}
def probe_agent(obs_dict):
    obs = api.to_observation_class(obs_dict)
    if obs.current is not None and not captured:
        captured["obs"] = obs
        captured["obs_dict"] = obs_dict
    sel = obs.select
    if sel is None:
        return []
    if len(sel.option) == 0:
        return []
    return [0]

env = make("cabt", configuration={"decks": [deck, deck]})
env.run([probe_agent, probe_agent])

# 捕まえた盤面で search_begin をテスト
if captured:
    obs = captured["obs"]
    state = obs.current
    mi = state.yourIndex
    me = state.players[mi]
    opp = state.players[1 - mi]
    
    # 隠れ情報をBasicポケモンで埋める
    basics = [c.cardId for c in api.all_card_data() if c.cardType == 0 and c.basic]
    fill = basics[0]
    
    yd = [fill] * me.deckCount
    yp = [fill] * len(me.prize)
    od = [fill] * opp.deckCount
    op = [fill] * len(opp.prize)
    oh = [fill] * opp.handCount
    oa = [fill] if (opp.active and len(opp.active) > 0 and opp.active[0] is None) else []
    
    print("deckCount:", me.deckCount, "handCount:", opp.handCount)
    try:
        ss = api.search_begin(obs, yd, yp, od, op, oh, oa, manual_coin=False)
        print("✅ search_begin 成功! searchId =", ss.searchId)
        result = api.search_step(ss.searchId, [0])
        print("✅ search_step 成功! error =", result.error)
        api.search_release(ss.searchId)
        api.search_end()
        print("✅ 全API動作確認OK")
    except Exception as e:
        print("❌ エラー:", type(e).__name__, str(e))
else:
    print("盤面をキャプチャできませんでした")

# %% [notebook cell 17]
import glob
import os
import tarfile
from pathlib import Path

CG_CANDIDATES = [
    "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg",
    "/kaggle/input/**/sample_submission/cg",
    "/kaggle/input/**/cg-lib/cg",
    "/kaggle/input/**/cg",
]

cg_path = None
for pattern in CG_CANDIDATES:
    matches = glob.glob(pattern, recursive=True)
    matches = [m for m in matches if os.path.isdir(m)]
    if matches:
        cg_path = matches[0]
        break

if cg_path is None:
    raise FileNotFoundError("Could not find the cg folder. Please check the competition input or sample submission files.")

required_files = ["main.py", "deck.csv"]
for file_name in required_files:
    if not os.path.exists(file_name):
        raise FileNotFoundError(f"Required file not found: {file_name}")

with tarfile.open("submission.tar.gz", "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add("deck.csv", arcname="deck.csv")
    tar.add(cg_path, arcname="cg")

print("cg folder:", cg_path)
print("Created:", Path("submission.tar.gz").resolve())

# %% [notebook cell 19]
import tarfile

with tarfile.open("submission.tar.gz", "r:gz") as tar:
    names = tar.getnames()

for name in names:
    print(name)
