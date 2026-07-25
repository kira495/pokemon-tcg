# Extracted from shinpeinishimura__notebook63c8527c8c.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
#This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [notebook cell 2]
import os
import sys
from collections import defaultdict

# ==========================================
# 0. SDK(cgモジュール)の全自動探索＆パス追加
# ==========================================
# Kaggle Notebook上でのテスト時および本番サーバー上でのパス不整合を解決
try:
    from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class
except ModuleNotFoundError:
    # 評価用サーバー上（/kaggle_simulations/agent/）で動作する場合のパス補正
    sys.path.insert(0, "/kaggle_simulations/agent")
    try:
        from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class
    except ModuleNotFoundError:
        # ローカル/Notebook評価時のインプットフォルダ全自動探索
        sdk_parent_path = None
        for root, dirs, files in os.walk('/kaggle/input'):
            if 'cg' in dirs:
                if os.path.exists(os.path.join(root, 'cg', 'api.py')):
                    sdk_parent_path = root
                    break
        if sdk_parent_path:
            sys.path.append(sdk_parent_path)
            from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class
        else:
            # それでも見つからない場合のプレースホルダー（評価時エラーを防ぐ）
            raise ModuleNotFoundError("cg module not found. Please attach the competition dataset to your notebook.")

"""
Mega Lucario ex Deck (Smart Dynamic Version)
This deck battles by strategically switching between Mega Lucario ex as the main attacker, and Hariyama and Solrock as secondary attackers.
Updated to support Meowth ex, Maximum Belt, Stone Fighting Energy, and hand disruption support cards from image_dd1a0d.png.
"""

# ==========================================
# デッキ(deck.csv)の全自動超回復ローダー
# ==========================================
my_deck = []
deck_loaded = False

# 探索するパスの候補リスト
possible_deck_paths = [
    "deck.csv",
    "/kaggle/working/deck.csv",
    "/kaggle_simulations/agent/deck.csv"
]

for path in possible_deck_paths:
    if os.path.exists(path):
        try:
            with open(path, "r") as file:
                csv = file.read().split("\n")
            temp_deck = []
            for line in csv:
                if line.strip():
                    temp_deck.append(int(line.strip()))
            if len(temp_deck) == 60:
                my_deck = temp_deck
                deck_loaded = True
                print(f"deck.csv successfully loaded from: {path}")
                break
        except Exception as e:
            pass

# 見つからない場合は/kaggle配下を再帰的に全探索
if not deck_loaded:
    for root, dirs, files in os.walk('/kaggle'):
        if 'deck.csv' in files:
            try:
                target_path = os.path.join(root, 'deck.csv')
                with open(target_path, "r") as file:
                    csv = file.read().split("\n")
                temp_deck = [int(line.strip()) for line in csv if line.strip()]
                if len(temp_deck) == 60:
                    my_deck = temp_deck
                    deck_loaded = True
                    print(f"deck.csv successfully auto-detected and loaded from: {target_path}")
                    break
            except:
                pass

# 【超重要フォールバック】何があってもエラーで落ちないように画像構築(60枚)を直接バックアップ
if not deck_loaded or len(my_deck) != 60:
    print("Warning: deck.csv not found or invalid. Using bulletproof in-memory fallback deck configuration.")
    my_deck = [
        673, 673,                                     # マクノシタ ×2
        674, 674,                                     # ハリテヤマ ×2
        675, 675,                                     # ルナトーン ×2
        676, 676,                                     # ソルロック ×2
        677, 677, 677, 677,                           # リオル ×4
        678, 678, 678,                                # メガルカリオex ×3
        1071,                                         # ニャースex ×1
        1142, 1142, 1142, 1142,                       # ファイティングゴング ×4
        1152, 1152, 1152,                             # ポケパッド ×3
        1121, 1121, 1121, 1121,                       # ハイパーボール ×4
        1141, 1141, 1141, 1141,                       # パワプロテイン ×4
        1123,                                         # ポケモンいれかえ ×1
        1174,                                         # ふうせん ×1
        1159,                                         # マキシマムベルト ×1
        1227, 1227, 1227, 1227,                       # リーリエの全力 ×4
        1201, 1201,                                   # サナ ×2
        1213, 1213, 1213,                             # ジャッジマン ×3
        1182, 1182,                                   # ボスの指令 ×2
        1206,                                         # アオキ of 矜持 ×1
        1252,                                         # グラビティマウンテン ×1
        1256,                                         # ミアレシティの闘技場 ×1
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6,                 # 基本闘エネルギー ×10
        20, 20                                        # ストーン闘エネルギー ×2
    ]

# Fetch card metadata database and create an ID-to-Card lookup table
all_card = all_card_data()
card_table = {c.cardId:c for c in all_card}

# ==========================================
# 1. 画像デッキに基づく定数定義（IDマッピング）
# ==========================================
Makuhita = 673                  # マクノシタ ×2
Hariyama = 674                  # ハリテヤマ ×2
Lunatone = 675                  # ルナトーン ×2
Solrock = 676                   # ソルロック ×2
Riolu = 677                     # リオル ×4
Mega_Lucario_ex = 678           # メガルカリオex ×3
Meowth_ex = 1071                # ニャースex ×1
Fighting_Gong = 1142            # ファイティングゴング ×4
Poke_Pad = 1152                 # ポケパッド ×3
Hyper_Ball = 1121               # ハイパーボール ×4
Premium_Power_Pro = 1141        # パワプロテイン ×4
Switch = 1123                   # ポケモンいれかえ ×1
Balloon = 1174                  # ふうせん ×1
Mx_Belt = 1159                  # マキシマムベルト ×1
Lillie_Determination = 1227     # リーリエの全力 ×4
Sana = 1201                     # サナ ×2
Judgeman = 1213                 # ジャッジマン ×3
Boss_Orders = 1182              # ボスの指令 ×2
Aoki_Skill = 1206               # アオキ of 矜持 ×1
Gravity_Mountain = 1252         # グラビティマウンテン ×1
Lumiose_City = 1256             # ミアレシティの闘技場 ×1
Basic_Fighting_Energy = 6       # 基本闘エネルギー ×10
Rock_Fighting_Energy = 20       # ストーン闘エネルギー ×2


class AttackPlan:
    attacker = -1
    target = -1
    attack_index = -1
    remain_hp = -1
    energy = False


plan = AttackPlan()
pre_turn = 0
ability_used = False


def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    """Helper function to safely extract a Card or Pokemon object from specific zones."""
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return ps.hand[index]
        case AreaType.DISCARD:
            return ps.discard[index]
        case AreaType.ACTIVE:
            return ps.active[index] if len(ps.active) > index else None
        case AreaType.BENCH:
            return ps.bench[index] if len(ps.bench) > index else None
        case AreaType.PRIZE:
            return ps.prize[index]
        case AreaType.STADIUM:
            return obs.current.stadium[index] if obs.current.stadium else None
        case AreaType.LOOKING:
            return obs.current.looking[index]
        case _:
            return None


def prize_count(pokemon: Pokemon) -> int:
    """Calculates how many Prize cards a Pokémon yields upon being Knocked Out, factoring in modifiers."""
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in pokemon.energyCards:
        if card.id == 12:  # Legacy Energy
            count -= 1
    for card in pokemon.tools:
        if card.id == 1172 and "Lillie" in data.name:  # Lillie’s Pearl
            count -= 1
    return max(0, count)


def pokemon_score(pokemon: Pokemon) -> int:
    """Heuristically evaluates the tactical worth of targeting a specific Pokémon on the opponent's field."""
    data = card_table[pokemon.id]
    score = prize_count(pokemon) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130
    
    id = pokemon.id
    # Noctowl, Fan Rotom, Archaludon ex, Meowth ex(1071)
    if id == 173 or id == 174 or id == 190 or id == Meowth_ex:
        score -= 200
    if id == 112 and len(pokemon.energies) >= 1:  # Munkidori
        score += 300
    score += pokemon.hp
    return score


def agent(obs_dict: dict) -> list[int]:
    """Main Agent Function.

    Each element in the returned list must be >= 0 and < len(obs.select.option).
    The list length must be between obs.select.minCount and obs.select.maxCount (inclusive), with no duplicate elements.
    """
    obs = to_observation_class(obs_dict)
    if obs.select == None:
        return my_deck
        
    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]
    my_prize = len(my_state.prize)

    global plan
    global pre_turn
    global ability_used
    if pre_turn != state.turn:
        pre_turn = state.turn
        plan = AttackPlan()
        ability_used = False
            
    field_counts = defaultdict(int)  # Number of cards per card ID on the Bench and in the Active Spot
    hand_counts = defaultdict(int)  # Number of cards per card ID in hand
    discard_counts = defaultdict(int)  # Number of cards per card ID in discard pile

    attacker1 = False
    attacker2 = False
    for card in my_state.active + my_state.bench:
        if card == None:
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
                if card.id == Switch:
                    can_switch = True
                elif card.id == Boss_Orders:
                    can_op_switch = True
            elif o.type == OptionType.EVOLVE:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card.id == Hariyama:
                    can_op_switch = True
            elif o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK:
                can_attack = True
                if o.attackId == 983:  # Mega Brave
                    can_use_mega_brave = True
        
        my_cards = [c for c in my_state.active + my_state.bench if c is not None]
        op_cards = [c for c in op_state.active + op_state.bench if c is not None]

        if state.turn >= 2:
            best_score = -1
            for i, my_pokemon in enumerate(my_cards):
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
                            base_score += 60 * min(3, discard_counts[Basic_Fighting_Energy] + discard_counts[Rock_Fighting_Energy])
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
                        # 闘エネルギーまたはストーン闘エネルギーを手札から貼れるか
                        has_hand_energy = (hand_counts[Basic_Fighting_Energy] >= 1 or hand_counts[Rock_Fighting_Energy] >= 1)
                        if has_hand_energy and not state.energyAttached:
                            energy_count += 1
                            if energy_count < energy_required:
                                continue
                            else:
                                more_energy = True
                        else:
                            continue

                    for j, op_pokemon in enumerate(op_cards):
                        if j != 0 and not can_op_switch:
                            break
                        damage = base_damage
                        data = card_table[op_pokemon.id]
                        if data.weakness == EnergyType.FIGHTING:
                            damage *= 2
                        elif data.resistance == EnergyType.FIGHTING:
                            damage -= 30
                        prize = 0
                        score = pokemon_score(op_pokemon)
                        if op_pokemon.hp <= damage:
                            prize = prize_count(op_pokemon)
                        else:
                            score *= damage / op_pokemon.hp
                        score += base_score
                            
                        if len(op_state.prize) <= prize:
                            score = 50000
                        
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
    
    # Attach energy score
    def energy_score(pokemon: Pokemon, active: bool) -> int:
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
        elif pokemon.id == Meowth_ex:
            score -= 100
        return score

    # Iterate over every possible option and assign a heuristic score.
    scores = []  # Score for each action
    for o in select.option:
        score = 0  # The default and baseline score is 0.
        if o.type == OptionType.NUMBER:
            score = o.number  # e.g., for "draw X cards"
        elif o.type == OptionType.YES:
            score = 1  # Prefer "Yes"
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card != None:
                energy_count = 0
                if isinstance(card, Pokemon):
                    energy_count = len(card.energies)
                if context == SelectContext.SWITCH or context == SelectContext.TO_ACTIVE:
                    # Selection of the Pokémon to send to the Active Spot
                    if o.playerIndex == my_index:
                        score += energy_count * 2
                        if o.index == plan.attacker - 1:
                            score += 100
                        if card.id == Mega_Lucario_ex:
                            if my_prize == 2 or my_prize == 3:
                                score += 8
                            else:
                                score += 20
                        elif card.id == Hariyama and energy_count >= 2:
                            score += 15
                        elif card.id == Makuhita and energy_count >= 2:
                            score += 10
                        elif card.id == Solrock:
                            score += 5
                        elif card.id == Riolu:
                            score += 4
                        elif card.id == Meowth_ex:
                            score += 1
                    else:
                        if o.index == plan.target - 1:
                            score += 100
                elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                    # Prioritize playing Riolu if going first, and Solrock if going second.
                    if card.id == Solrock:
                        if state.firstPlayer == my_index:
                            score = 2
                        else:
                            score = 4
                    elif card.id == Riolu:
                        score = 3
                    elif card.id == Makuhita:
                        score = 1
                    elif card.id == Meowth_ex:
                        score = 1
                elif context == SelectContext.TO_HAND:
                    score = 200 - hand_counts[card.id] * 100
                    if card.id == Makuhita:
                        if field_counts[card.id] >= 1:
                            score -= 10
                        else:
                            score += 10
                    elif card.id == Hariyama:
                        if field_counts[Makuhita] >= 1:
                            score += 20
                        else:
                            score -= 20
                    elif card.id == Lunatone:
                        if field_counts[card.id] >= 1:
                            score -= 250
                        else:
                            score += 60
                    elif card.id == Solrock:
                        if field_counts[card.id] >= 1:
                            score -= 250
                        else:
                            score += 50
                    elif card.id == Riolu:
                        if field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 2:
                            score -= 150
                        elif field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 1:
                            score -= 3
                        else:
                            score += 40
                    elif card.id == Mega_Lucario_ex:
                        if field_counts[Riolu] >= 1:
                            score += 40
                        else:
                            score -= 15
                    elif card.id == Meowth_ex:
                        if field_counts[card.id] >= 1:
                            score -= 250
                        else:
                            score += 45
                    elif card.id in [Basic_Fighting_Energy, Rock_Fighting_Energy]:
                        if not ability_used or not state.energyAttached:
                            score += 30
                        else:
                            score -= 1
                elif context == SelectContext.ATTACH_FROM:
                    score = energy_score(card, o.area == AreaType.ACTIVE)
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            data = card_table[card.id]
            if data.cardType == CardType.POKEMON:
                score = 20000
                if card.id in [Lunatone, Solrock, Meowth_ex]:
                    if field_counts[card.id] >= 1:
                        score = -1
                elif card.id == Riolu:
                    if field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 2:
                        score = -1
            else:
                score = 10000
                if card.id == Switch:
                    if plan.attacker <= 0:
                        score = -1
                    else:
                        score = 6000
                elif card.id == Hyper_Ball:
                    score = 8000 # ハイパーボールで進化・必要なカードをサーチ
                elif card.id == Premium_Power_Pro:
                    if state.supporterPlayed and plan.remain_hp <= 0:
                        score = -1
                    elif not can_attack:
                        if not state.supporterPlayed and hand_counts[Sana] > 0 and hand_counts[Lillie_Determination] == 0:
                            score = 3050
                        else:
                            score = -1
                    else:
                        score = 5000
                elif card.id == Boss_Orders:
                    if plan.target >= 1:
                        score = 3200
                    else:
                        score = -1
                elif card.id == Sana:
                    score = 3000
                elif card.id == Judgeman:
                    # 相手の手札が多いとき、または自分の手札が極端に少ないときに妨害を兼ねてプレイ
                    score = 3150
                elif card.id == Lillie_Determination:
                    score = 3100
                elif card.id == Aoki_Skill:
                    score = 3250  # アオキの矜持を優先的に使用して展開を強化
                elif card.id == Gravity_Mountain:
                    if stadium_id == 0:
                        score = -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if card.id == Mx_Belt: # マキシマムベルト(ACE SPEC)をアタッカーに装備
                score = 7500
                if pokemon.id == Riolu:
                    score += 100
                elif pokemon.id == Mega_Lucario_ex:
                    score += 350 # メガルカリオexに装備させて火力大幅アップ！
            elif card.id == Balloon: # ふうせん
                score = 7000
                if pokemon.id == Lunatone or pokemon.id == Solrock:
                    score += 150 # システムポケモンをにげやすくする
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
            score = 9000 + len(pokemon.energies)
            if pokemon.id == Makuhita and plan.target == 0:
                score = -1
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card.id in [1256, 1267]: # ミアレシティの闘技場などのスタジアム特性
                score = 1
            else:
                score = 30000
        elif o.type == OptionType.RETREAT:
            if plan.attacker >= 1:
                score = 2000
            else:
                score = -1
        elif o.type == OptionType.ATTACK:
            score = 1000
            if plan.attack_index == 1:
                if o.attackId == 983:  # Mega Brave
                    score += 100
            else:
                if o.attackId != 983:
                    score += 100

        scores.append(score)

    # Select in descending order of score
    desc_indices = [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]
    if context == SelectContext.MAIN:
        o = select.option[desc_indices[0]]
        if o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card.id == Lunatone:
                ability_used = True
    return desc_indices[:select.maxCount]

# %% [notebook cell 3]
import os
import sys

# ==========================================
# 0. SDK(cgモジュール)の全自動探索＆パス追加
# ==========================================
print("SDK(cgモジュール)を全力で捜索中...")

sdk_parent_path = None
# /kaggle/input 以下をすべて探索
for root, dirs, files in os.walk('/kaggle/input'):
    if 'cg' in dirs:
        # cgフォルダの中に api.py があるか確認（本物のSDKか判定）
        if os.path.exists(os.path.join(root, 'cg', 'api.py')):
            sdk_parent_path = root
            break

if sdk_parent_path:
    print(f"SDKの発見 (場所: {sdk_parent_path})")
    if sdk_parent_path not in sys.path:
        sys.path.append(sdk_parent_path)
        
    # パスを通したのでインポートを実行
    from cg.api import all_card_data
    print("モジュールのインポート成功\n")
else:
    # データセット自体が存在しない場合のエラーメッセージ
    print("\nエラー: 環境内に 'cg' モジュールが全く存在しません。")
    print("シミュレータ(SDK)のデータセットが、このノートブックに紐付いていません。")
    print("Kaggle画面右側の「Add Input (または Add Data)」ボタンを押し、コンペティションのシミュレータデータ（'cg-lib'等が含まれるもの）をノートブックに追加してから、再度実行してください。\n")
    # これ以上進めないので強制終了
    raise ModuleNotFoundError("cg module not found in /kaggle/input/")


# ==========================================
# 1. 定数の定義
# ==========================================
Makuhita = 673
Hariyama = 674
Lunatone = 675
Solrock = 676
Riolu = 677
Mega_Lucario_ex = 678
Hyper_Ball = 1121
Switch = 1123
Premium_Power_Pro = 1141
Fighting_Gong = 1142
Poke_Pad = 1152
Balloon = 1174
Mx_Belt = 1159
Boss_Orders = 1182
Carmine = 1192
Judgeman = 1213
Lillie_Determination = 1227
Aoki_Skill = 1206
Gravity_Mountain = 1252
Rocket_Tower = 1256
Basic_Fighting_Energy = 6
Rock_Fighting_Energy = 20

# ==========================================
# 2. 関数の定義
# ==========================================
def setup_game_data():
    """デッキの作成と、カードデータベースの構築を行う関数"""
    
    deck_recipe = {
        Makuhita: 2,
        Hariyama: 2,
        Lunatone: 2,
        Solrock: 2,
        Riolu: 4,
        Mega_Lucario_ex: 3,
        Hyper_Ball: 4,
        Switch: 2,
        Premium_Power_Pro: 4,
        Fighting_Gong: 4,
        Poke_Pad: 3,
        Balloon: 1,
        Mx_Belt: 1,
        Boss_Orders: 2,
        Carmine: 2,
        Judgeman: 3,
        Lillie_Determination: 4,
        Aoki_Skill: 1,
        Gravity_Mountain: 1,
        Rocket_Tower: 1,
        Basic_Fighting_Energy: 10,
        Rock_Fighting_Energy: 2
    }

    my_deck = []
    for card_id, count in deck_recipe.items():
        my_deck.extend([card_id] * count)
        
    if len(my_deck) != 60:
        print(f"警告: デッキの枚数が {len(my_deck)} 枚です。")

    all_card = all_card_data()
    card_table = {c.cardId: c for c in all_card}
    
    return my_deck, card_table

# ==========================================
# 3. 実行と結果の確認
# ==========================================
my_deck, card_table = setup_game_data()

print(f"デッキの総枚数: {len(my_deck)} 枚")
print("デッキの中身(IDのリスト):")
print(my_deck)

# %% [notebook cell 4]
import os
import sys
from collections import defaultdict

# ==========================================
# 0. パス補正とSDKのインポート
# ==========================================
try:
    from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class
except ModuleNotFoundError:
    sys.path.insert(0, "/kaggle_simulations/agent")
    from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

"""
Standard Test Dummy Agent (Mega Abomasnow ex & Kyogre version)
Pilots a Water/Grass deck using different card configurations than Player 1.
"""

# デッキ(enemy_deck.csv)の自動検出と読み込み
my_deck = []
deck_loaded = False
possible_deck_paths = ["enemy_deck.csv", "/kaggle/working/enemy_deck.csv", "/kaggle_simulations/agent/enemy_deck.csv"]

for path in possible_deck_paths:
    if os.path.exists(path):
        try:
            with open(path, "r") as file:
                csv = file.read().split("\n")
            temp_deck = [int(line.strip()) for line in csv if line.strip()]
            if len(temp_deck) == 60:
                my_deck = temp_deck
                deck_loaded = True
                break
        except:
            pass

if not deck_loaded:
    # 万が一見つからなかった場合のメガユキノオーexデッキ 60枚の予備バックアップ
    # (ユキカブリ, メガユキノオーex, カイオーガ, 大量の基本水エネルギー等で構成)
    my_deck = [
        613, 613, 613, 613,                           # ユキカブリ ×4 (仮)
        614, 614, 614,                                 # メガユキノオーex ×3 (仮)
        615,                                           # カイオーガ ×1 (仮)
        1121, 1121, 1121,                             # ハイパーボール ×3
        1227, 1227, 1227, 1227,                       # リーリエの全力 ×4
        1192, 1192, 1192, 1192,                       # カツレ ×4
        1152, 1152,                                   # ポケパッド ×2
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2,                 # 基本水エネルギー ×43
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 2, 2
    ]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

class AttackPlan:
    attacker = -1
    target = -1
    attack_index = -1
    remain_hp = -1
    energy = False

plan = AttackPlan()
pre_turn = 0

def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK: return obs.select.deck[index]
        case AreaType.HAND: return ps.hand[index]
        case AreaType.DISCARD: return ps.discard[index]
        case AreaType.ACTIVE: return ps.active[index] if len(ps.active) > index else None
        case AreaType.BENCH: return ps.bench[index] if len(ps.bench) > index else None
        case _: return None

def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck
        
    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    global plan, pre_turn
    if pre_turn != state.turn:
        pre_turn = state.turn
        plan = AttackPlan()

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    for card in my_state.active + my_state.bench:
        if card: field_counts[card.id] += 1
    for card in my_state.hand:
        if card: hand_counts[card.id] += 1

    # アタックプランの設定
    if context == SelectContext.MAIN and state.turn >= 2:
        my_cards = [c for c in my_state.active + my_state.bench if c is not None]
        op_cards = [c for c in op_state.active + op_state.bench if c is not None]
        best_score = -1
        for i, my_pokemon in enumerate(my_cards):
            # メガユキノオーexはワザ必要エネルギーが2
            energy_req = 2 if getattr(card_table.get(my_pokemon.id), 'megaEx', False) else 1
            damage = 180 if getattr(card_table.get(my_pokemon.id), 'megaEx', False) else 30
            
            energy_count = len(my_pokemon.energies)
            if energy_count >= energy_req:
                for j, op_pokemon in enumerate(op_cards):
                    score = op_pokemon.hp - damage
                    if score <= 0: score = 10000
                    if i == 0: score += 500
                    if score > best_score:
                        best_score = score
                        plan.attacker = i
                        plan.target = j

    # 各アクションのスコアリング
    scores = []
    for o in select.option:
        score = 0
        if o.type == OptionType.YES:
            score = 1
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card:
                if context in [SelectContext.SWITCH, SelectContext.TO_ACTIVE]:
                    if getattr(card_table.get(card.id), 'megaEx', False): score = 200
                    else: score = 50
                elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                    # たねポケモンを最優先
                    score = 100 if not getattr(card_table.get(card.id), 'stage1', False) else 10
                elif context == SelectContext.TO_HAND:
                    score = 50
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            # ポケモンを展開
            if getattr(card_table.get(card.id), 'cardType', None) == CardType.POKEMON:
                score = 20000 if field_counts[card.id] < 2 else -1
            else:
                score = 10000
        elif o.type == OptionType.ATTACH:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = 8000
            # バトル場・メガシンカ候補にアタッチ
            if getattr(card_table.get(pokemon.id), 'megaEx', False): score += 500
            elif o.inPlayArea == AreaType.ACTIVE: score += 100
        elif o.type == OptionType.EVOLVE:
            score = 15000
        elif o.type == OptionType.ABILITY:
            score = 30000
        elif o.type == OptionType.ATTACK:
            score = 1000

        scores.append(score)

    desc_indices = [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]
    return desc_indices[:select.maxCount]

# %% [notebook cell 5]
import os
import sys
import shutil

# ==========================================
# 1. SDK (cgモジュール) の全自動探索 & コピー
# ==========================================
print("=== [STEP 1] 対戦環境のセットアップ ===")
print(f"カレントディレクトリ: {os.getcwd()}")

# 古い複製がある場合は一度クリーンアップ
if os.path.exists('cg'):
    print("既存 of 'cg' ディレクトリをクリーンアップします...")
    shutil.rmtree('cg')

# Kaggleのインプットフォルダ以下から本物の SDK を自動探索してコピー
sdk_copied = False
for root, dirs, files in os.walk('/kaggle/input'):
    if 'cg' in dirs:
        source_path = os.path.join(root, 'cg')
        if os.path.exists(os.path.join(source_path, 'api.py')):
            print(f"Kaggleの入力領域から 'cg' を検出し、コピーします: {source_path}")
            shutil.copytree(source_path, 'cg')
            sdk_copied = True
            break

if sdk_copied:
    print("-> SDK (cgモジュール) のコピーが完了しました！\n")
else:
    print("-> '/kaggle/input' 内に 'cg' フォルダは見つかりませんでした。")
    print("   すでにインポートパスが通っている、または提出サーバー上での実行を想定します...\n")


# ==========================================
# 1.5. main.py (エージェントコード) の自動検証と修復
# ==========================================
print("=== [STEP 1.5] main.py の存在チェックと自動修復 ===")
main_py_found = False

# 現在のディレクトリに main.py があるか確認
if os.path.exists("main.py"):
    print("-> main.py は現在のディレクトリに正しく存在しています。")
    main_py_found = True
else:
    print("警告: 現在のディレクトリに 'main.py' が見つかりません。")
    print("Kaggleのシステムフォルダを全自動で探索し、配置を試みます...")
    
    # Kaggle内の別の場所に退避していないか全探索
    for root, dirs, files in os.walk('/kaggle'):
        if 'main.py' in files and root != os.getcwd():
            source_main = os.path.join(root, 'main.py')
            print(f"-> 別の場所で 'main.py' を発見しました: {source_main}")
            print(f"   カレントディレクトリ ({os.getcwd()}/main.py) へ複製します...")
            try:
                shutil.copy(source_main, "main.py")
                main_py_found = True
                print("-> main.py の救出と配置に成功しました！\n")
                break
            except Exception as copy_err:
                print(f"   コピー中にエラーが発生しました: {copy_err}")

# それでも main.py が見つからなかった場合の分かりやすいエラーガイド
if not main_py_found:
    print("\n❌ 致命的なエラー: AIの本体プログラム 'main.py' が完全に欠落しています。")
    print("【解決方法】")
    print("1. Notebook上の「最強ルカリオAI (%%writefile main.py から始まるコード)」のセルを探してください。")
    print("2. そのセルの実行ボタン（再生マーク）を一度クリックして、AIのプログラムを保存（書き込み）してください。")
    print("3. その後、もう一度この対戦実行セルを実行してください。\n")
    raise FileNotFoundError("main.py が作業環境内に作成されていません。")


# ==========================================
# 1.7. 評価シミュレータ用仮想空間 (/kaggle_simulations/agent/) の自動再現
# ==========================================
print("=== [STEP 1.7] 評価シミュレータ環境の再現と配置 ===")
agent_dir = "/kaggle_simulations/agent"

try:
    if not os.path.exists(agent_dir):
        print(f"-> 評価用仮想ディレクトリ {agent_dir} を作成します。")
        os.makedirs(agent_dir, exist_ok=True)
    else:
        print(f"-> 評価用仮想ディレクトリ {agent_dir} は存在しています。")

    # deck.csvを仮想ディレクトリに配置
    deck_source = None
    if os.path.exists("deck.csv"):
        deck_source = "deck.csv"
    else:
        for root, dirs, files in os.walk('/kaggle'):
            if 'deck.csv' in files and "/kaggle_simulations" not in root:
                deck_source = os.path.join(root, 'deck.csv')
                break

    if deck_source:
        print(f"-> deck.csv ({deck_source}) を {agent_dir}/deck.csv へコピーします。")
        shutil.copy(deck_source, os.path.join(agent_dir, "deck.csv"))
        if not os.path.exists("deck.csv") and deck_source != "deck.csv":
            shutil.copy(deck_source, "deck.csv")
    else:
        print("⚠️ 警告: deck.csv が見つかりません。")

    # main.py と enemy_agent.py もシミュレータ仮想領域に予備コピーしておく
    print(f"-> main.py を {agent_dir}/main.py へ予備コピーします。")
    shutil.copy("main.py", os.path.join(agent_dir, "main.py"))
    
    if os.path.exists("enemy_agent.py"):
        print(f"-> enemy_agent.py を {agent_dir}/enemy_agent.py へ予備コピーします。")
        shutil.copy("enemy_agent.py", os.path.join(agent_dir, "enemy_agent.py"))
    
    print("-> シミュレータ仮想空間の構築が100%成功しました！\n")

except Exception as setup_err:
    print(f"⚠️ [警告] シミュレータ環境構築中にエラーが発生しました（無視して進みます）: {setup_err}")


# ==========================================
# 2. シミュレータの起動と対戦の実行
# ==========================================
print("=== [STEP 2] 対戦シミュレーション開始 ===")

try:
    from kaggle_environments import make
    env = make("cabt", debug=True)
    
    # 【強さ固定の対決設定】
    #   player1: あなたが調整した最強ルカリオAI ("main.py")
    #   player2: 強さが固定された標準的テストAI ("enemy_agent.py")
    #   ※ 完全ミラー対決をテストしたい場合は ["main.py", "main.py"] にしてください。
    player1 = "main.py"
    player2 = "enemy_agent.py" if os.path.exists("enemy_agent.py") else "random"
    
    print(f"⚔️ 対戦を開始します: [Player 1] {player1} VS [Player 2] {player2} ...")
    env.run([player1, player2])
    print("🏁 対戦が正常に終了しました！結果を集計します。\n")
    
    # ==========================================
    # 3. 対戦結果とログの日本語出力 (詳細アクション翻訳機能搭載)
    # ==========================================
    print("=== [STEP 3] 試合結果の解析 ===")
    
    # 勝敗と報酬の確認
    for i, agent_state in enumerate(env.state):
        status = agent_state.get('status', 'UNKNOWN')
        reward = agent_state.get('reward', 'None')
        name = "Smart Lucario AI" if i == 0 else "Benchmark Enemy AI" if player2 == "enemy_agent.py" else "Random AI"
        
        if status == 'DONE' and reward == 1:
            print(f"🏆 Player {i+1} [{name}]: 勝利！ (報酬: {reward})")
        elif status == 'DONE' and reward == 0:
            print(f"💀 Player {i+1} [{name}]: 敗北、または引き分け (報酬: {reward})")
        elif status == 'INVALID':
            print(f"❌ Player {i+1} [{name}]: 失格（ルール違反・エラー）")
            if 'error' in agent_state and agent_state['error']:
                print(f"   └ 原因詳細: {agent_state['error']}")
        else:
            print(f"⏳ Player {i+1} [{name}]: ステータス: {status} (報酬: {reward})")

    # ==========================================
    # 詳細実況解説用データベースロード
    # ==========================================
    has_cg_helper = False
    card_table = {}
    try:
        if os.getcwd() not in sys.path:
            sys.path.append(os.getcwd())
        from cg.api import to_observation_class, AreaType, OptionType, all_card_data
        
        all_cards = all_card_data()
        card_table = {c.cardId: c for c in all_cards}
        has_cg_helper = True
    except Exception as api_err:
        print(f"⚠️ [警告] ログ詳細翻訳用のcgモジュール読み込みに失敗しました（簡易版を表示します）: {api_err}")

    def get_card_name_jp(card_id):
        if not card_id or card_id not in card_table:
            return f"カードID:{card_id}"
        card_data = card_table[card_id]
        name_jp = getattr(card_data, 'nameJp', None) or getattr(card_data, 'name_jp', None)
        if name_jp:
            return name_jp
        return card_data.name

    def get_pokemon_name_on_field(obs, area, index, player_idx):
        try:
            ps = obs.current.players[player_idx]
            pokemon = ps.active[index] if area == AreaType.ACTIVE else ps.bench[index]
            if pokemon:
                return get_card_name_jp(pokemon.id)
        except:
            pass
        return f"{area.name}[{index}]"

    print(f"\n総ターン数 (Steps): {len(env.steps)}")
    
    print("\n=== 🔴 実況解説対戦ログ (詳細翻訳版) ===")
    step_count = 0
    for step in env.steps:
        if step_count < 2:
            step_count += 1
            continue
            
        for player_idx, action_data in enumerate(step):
            action = action_data.get('action')
            observation = action_data.get('observation')
            
            if action is not None and len(action) > 0 and observation is not None:
                p_name = "Player 1 (あなたのAI)" if player_idx == 0 else "Player 2 (固定敵AI)"
                
                if has_cg_helper:
                    try:
                        obs = to_observation_class(observation)
                        select = obs.select
                        if select and select.option:
                            descriptions = []
                            for act_idx in action:
                                if act_idx < len(select.option):
                                    opt = select.option[act_idx]
                                    
                                    # 仕様変更バグ対応：opt.type が int の場合は安全にコンバート
                                    opt_type_val = opt.type
                                    if hasattr(opt_type_val, 'name'):
                                        opt_type_name = opt_type_val.name
                                    else:
                                        # 数値の場合、cg.api の定義に基づいて判定
                                        try:
                                            opt_type_name = OptionType(opt_type_val).name
                                        except:
                                            opt_type_name = "UNKNOWN"
                                    
                                    if opt_type_name == "PLAY":
                                        card = obs.current.players[obs.current.yourIndex].hand[opt.index]
                                        descriptions.append(f"[{act_idx}]手札から『{get_card_name_jp(card.id)}』を使用・ベンチに出す")
                                        
                                    elif opt_type_name == "EVOLVE":
                                        card = obs.current.players[obs.current.yourIndex].hand[opt.index]
                                        t_name = get_pokemon_name_on_field(obs, opt.inPlayArea, opt.inPlayIndex, obs.current.yourIndex)
                                        descriptions.append(f"[{act_idx}]『{t_name}』を『{get_card_name_jp(card.id)}』に進化させる")
                                        
                                    elif opt_type_name == "ATTACH":
                                        card = obs.current.players[obs.current.yourIndex].hand[opt.index]
                                        t_name = get_pokemon_name_on_field(obs, opt.inPlayArea, opt.inPlayIndex, obs.current.yourIndex)
                                        descriptions.append(f"[{act_idx}]手札の『{get_card_name_jp(card.id)}』を『{t_name}』につける")
                                        
                                    elif opt_type_name == "ATTACK":
                                        descriptions.append(f"[{act_idx}]バトル場でワザを選択 (ワザID: {opt.attackId})")
                                        
                                    elif opt_type_name == "RETREAT":
                                        descriptions.append(f"[{act_idx}]にげる を宣言してベンチに下がる")
                                        
                                    elif opt_type_name == "ABILITY":
                                        descriptions.append(f"[{act_idx}]特性（アビリティ）を使用 (ID: {opt.index})")
                                        
                                    elif opt_type_name == "YES":
                                        descriptions.append(f"[{act_idx}]『はい (Yes)』を選択")
                                        
                                    elif opt_type_name == "NO":
                                        descriptions.append(f"[{act_idx}]『いいえ (No)』を選択")
                                        
                                    elif opt_type_name == "NUMBER":
                                        descriptions.append(f"[{act_idx}]数値を『{opt.number}』に決定")
                                        
                                    elif opt_type_name == "CARD":
                                        card = None
                                        try:
                                            p_idx = opt.playerIndex
                                            ps = obs.current.players[p_idx]
                                            area_val = opt.area
                                            area_name = area_val.name if hasattr(area_val, 'name') else AreaType(area_val).name
                                            
                                            if area_name == "DECK": card = obs.select.deck[opt.index]
                                            elif area_name == "HAND": card = ps.hand[opt.index]
                                            elif area_name == "DISCARD": card = ps.discard[opt.index]
                                            elif area_name == "ACTIVE": card = ps.active[opt.index]
                                            elif area_name == "BENCH": card = ps.bench[opt.index]
                                            elif area_name == "LOOKING": card = obs.current.looking[opt.index]
                                        except:
                                            pass
                                        c_name = get_card_name_jp(card.id) if card else f"インデックス[{opt.index}]"
                                        area_label = area_val.name if hasattr(area_val, 'name') else AreaType(area_val).name
                                        descriptions.append(f"[{act_idx}]{area_label}から『{c_name}』を選択")
                                    else:
                                        descriptions.append(f"[{act_idx}]アクションを実行 (タイプ: {opt_type_name})")
                                else:
                                    descriptions.append(f"[{act_idx}]範囲外インデックス")
                                    
                            action_desc = " ➔ ".join(descriptions)
                            print(f"[ターン {step_count}] {p_name}: {action_desc}")
                        else:
                            print(f"[ターン {step_count}] {p_name} の選択アクションID: {action}")
                    except Exception as parse_err:
                        print(f"[ターン {step_count}] {p_name} の選択アクションID: {action} (翻訳エラー: {parse_err})")
                else:
                    print(f"[ターン {step_count}] {p_name} の選択アクションID: {action}")
        step_count += 1

except Exception as e:
    print(f"\n❌ エラーが発生しました: {e}")

# %% [notebook cell 6]
 import os
import tarfile
import shutil

print("=== [STEP 1] 提出用ファイルの検証と自動救出 ===")

files_ready = True

# 1. main.py の確認と救出
if not os.path.exists("main.py"):
    print("⚠️ 警告: カレントディレクトリに 'main.py' が見つかりません。自動探索を開始します...")
    for root, dirs, files in os.walk('/kaggle'):
        if 'main.py' in files and "/kaggle_simulations" not in root:
            found_path = os.path.join(root, 'main.py')
            print(f"-> 'main.py' を発見しました: {found_path} ➔ コピーします。")
            shutil.copy(found_path, "main.py")
            break
    else:
        print("❌ エラー: 'main.py' (AIエージェントコード) が環境内に見つかりません。")
        print("   Notebook上で %%writefile main.py から始まるセルを実行してからお試しください。")
        files_ready =False
else:
    print("-> main.py: OK")

# 2. deck.csv の確認と救出
if not os.path.exists("deck.csv"):
    print("⚠️ 警告: カレントディレクトリに 'deck.csv' が見つかりません。自動探索を開始します...")
    for root, dirs, files in os.walk('/kaggle'):
        if 'deck.csv' in files and "/kaggle_simulations" not in root:
            found_path = os.path.join(root, 'deck.csv')
            print(f"-> 'deck.csv' を発見しました: {found_path} ➔ コピーします。")
            shutil.copy(found_path, "deck.csv")
            break
    else:
        # 万が一 deck.csv が消えていた場合、自動でメガルカリオexデッキをここに再構築する
        print("-> [自動救出機能] deck.csv が消滅していたため、画像 image_dd1a0d.png のルカリオデッキを自動再構築します...")
        backup_deck = [
            673, 673,                                     # マクノシタ ×2
            674, 674,                                     # ハリテヤマ ×2
            675, 675,                                     # ルナトーン ×2
            676, 676,                                     # ソルロック ×2
            677, 677, 677, 677,                           # リオル ×4
            678, 678, 678,                                # メガルカリオex ×3
            1071,                                         # ニャースex ×1
            1142, 1142, 1142, 1142,                       # ファイティングゴング ×4
            1152, 1152, 1152,                             # ポケパッド ×3
            1121, 1121, 1121, 1121,                       # ハイパーボール ×4
            1141, 1141, 1141, 1141,                       # パワプロテイン ×4
            1123,                                         # ポケモンいれかえ ×1
            1174,                                         # ふうせん ×1
            1159,                                         # マキシマムベルト ×1
            1227, 1227, 1227, 1227,                       # リーリエの全力 ×4
            1201, 1201,                                   # サナ ×2
            1213, 1213, 1213,                             # ジャッジマン ×3
            1182, 1182,                                   # ボスの指令 ×2
            1206,                                         # アオキ of 矜持 ×1
            1252,                                         # グラビティマウンテン ×1
            1256,                                         # ミアレシティの闘技場 ×1
            6, 6, 6, 6, 6, 6, 6, 6, 6, 6,                 # 基本闘エネルギー ×10
            20, 20                                        # ストーン闘エネルギー ×2
        ]
        with open("deck.csv", "w") as f:
            f.write("\n".join(str(cid) for cid in backup_deck))
        print("-> deck.csv: 自動再構築が完了しました！")
else:
    print("-> deck.csv: OK")

if files_ready:
    print("\n=== [STEP 2] submission.tar.gz の作成 ===")
    archive_name = "submission.tar.gz"
    
    # 古いアーカイブがあれば一度消去
    if os.path.exists(archive_name):
        os.remove(archive_name)
        
    try:
        # 提出フォルダ構成のルールに則り、直下にファイルをフラットに圧縮
        with tarfile.open(archive_name, "w:gz") as tar:
            print("-> main.py をアーカイブに追加中...")
            tar.add("main.py", arcname="main.py")
            
            print("-> deck.csv をアーカイブに追加中...")
            tar.add("deck.csv", arcname="deck.csv")
            
        print(f"\n🎉 提出用ファイル '{archive_name}' の作成が100%成功しました！")
        print("【提出手順】")
        print("1. Kaggle Notebook右上にある 'Save Version' をクリックします。")
        print("2. 'Save & Run All' を選んでコミットを実行します。")
        print("3. コミット完了後、Notebook画面の 'Output (出力)' タブからこのファイルを 'Submit' してください！\n")
        
    except Exception as compress_err:
        print(f"❌ 圧縮中に致命的なエラーが発生しました: {compress_err}")
else:
    print("\n⚠️ ファイルの準備ができていないため、作成処理を中止しました。")
