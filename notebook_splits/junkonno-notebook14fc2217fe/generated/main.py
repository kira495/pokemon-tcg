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