# Extracted from junkonno__notebook14fc2217fe.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# [IPython cell magic] %%writefile main.py
import os
import random
from cg.api import to_observation_class

# deck.csvの読み込み
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\n")

my_deck = [int(csv[i]) for i in range(60)]

def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    
    # 最初期はデッキのリストを返す
    if obs.select is None:
        return my_deck
        
    select = obs.select
    num_options = len(select.option)
    
    # 選択できる最小・最大数（安全策としてデフォルト1）
    min_count = getattr(select, "minCount", 1)
    max_count = getattr(select, "maxCount", 1)
    
    # 1つも選択肢がない場合は空リストを返す
    if num_options == 0:
        return []
        
    choose_count = random.randint(min_count, max_count)
    choose_count = min(choose_count, num_options)
    
    return random.sample(range(num_options), choose_count)

# %% [notebook cell 2]
import glob
import os
import tarfile

with tarfile.open("submission.tar.gz", "w:gz") as tar:
    # 1. main.py を追加
    tar.add("main.py", arcname="main.py")
    
    # 2. 'cg' ライブラリを確実に見つける
    # input 以下のすべての階層から 'cg' というフォルダを探します
    cg_paths = glob.glob('/kaggle/input/**/cg', recursive=True)
    if not cg_paths:
        # 万が一見つからない場合の予備ルート（大文字小文字など）
        cg_paths = glob.glob('/kaggle/input/competitions/**/cg', recursive=True)
        
    if cg_paths:
        # 見つかった最初のパスを使用
        tar.add(cg_paths[0], arcname="cg")
        print(f"✓ cg ライブラリを追加しました: {cg_paths[0]}")
    else:
        raise FileNotFoundError("KaggleのInput内に 'cg' フォルダが見つかりません。右メニューからデータを追加しているか確認してください。")
    
    # 3. deck.csv を探して追加
    deck_paths = glob.glob('/kaggle/input/**/deck.csv', recursive=True)
    if deck_paths:
        tar.add(deck_paths[0], arcname="deck.csv")
        print(f"✓ deck.csv を追加しました: {deck_paths[0]}")
    else:
        raise FileNotFoundError("KaggleのInput内に 'deck.csv' が見つかりません。")

print("\n🎉 submission.tar.gz の作成が正常に完了しました！")

# %% [notebook cell 3]
import os
print(os.listdir('/kaggle/input'))
