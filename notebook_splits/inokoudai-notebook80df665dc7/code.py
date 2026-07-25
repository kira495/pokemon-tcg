# Extracted from inokoudai__notebook80df665dc7.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# This Python 3 environment comes with many helpful analytics libraries installed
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
