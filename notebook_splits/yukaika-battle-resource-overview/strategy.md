# Pokemon Battle Log Batch Analysis: Oracle vs Legal LightGBM

> Extracted from `yukaika__battle-resource-overview.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokemon Battle Log Batch Analysis: Oracle vs Legal LightGBM

This notebook reads many battle JSON logs from `.json` files or `.zip` archives, parses battle trajectories, and trains two LightGBM win-rate models.

- **ORACLE / 神視点あり**: uses hidden-zone contents such as opponent hand and opponent deck when the JSON contains them. Good for analysis, not directly safe for deployment.
- **LEGAL / 実戦寄り**: excludes opponent hidden-zone contents and exact own-deck contents by default. Good for features closer to what an actual player/agent can observe.

Per-battle graphs and deck panels are displayed for only `MAX_DISPLAY_BATTLES` battles to keep output light.

## Responsible use / publishing note

- Use this notebook only for your own battle logs, or logs you have permission to analyze.
- Do not publish private battle logs, personal identifiers, access tokens, cookies, API keys, or other secrets.
- This notebook reads local JSON files from Kaggle input. It is not intended to scrape, poll, or repeatedly access external servers.
- Keep usage lightweight: attach a small dataset of saved logs and avoid unnecessary repeated reruns.
- Before publishing, replace the placeholders in the settings cell below with your own Kaggle input path and player name.

This notebook is for exploratory analysis and visualization; it does not submit agents, automate matchmaking, or perform network access.

<!-- notebook cell 2 -->

## 日本語メモ：このノートブックでできること

このノートブックは、ポケモンカードAI対戦の大量のバトルログを `.json` または `.zip` から読み込み、各ターンの状態を表形式に変換して、LightGBMで勝率予測モデルを学習します。

学習するモデルは大きく2種類です。

- **ORACLE / 神視点ありモデル**  
  JSONに含まれている場合、相手の手札や相手の山札の中身など、実戦では本来見えない情報も使います。  
  「勝敗と強く関係している隠れた要素」を調べる分析用です。実戦AIにそのまま入れるのは危険です。

- **LEGAL / 実戦寄りモデル**  
  相手の手札・山札の中身や、正確な自分の山札の中身をデフォルトでは使いません。  
  手札枚数、山札枚数、サイド差、盤面、ベンチ、見えているex数、自分の手札カテゴリなど、実際のプレイヤーやエージェントが観測しやすい情報に寄せたモデルです。

1試合ごとの形勢推移グラフやデッキ表示は、出力が重くなりすぎないように `MAX_DISPLAY_BATTLES` 件だけ表示します。LightGBMの学習自体は、読み込めた全ログを使います。

### 簡単な使い方

1. Kaggle Datasetにバトルログを置きます。`.json` を直接置いても、複数の `.json` をまとめた `.zip` でもOKです。
2. 次の設定セルでパスを確認します。

```python
LOG_DIR = "/kaggle/input/datasets/yukaika/battle-data"
CARD_DATA_PATH = "/kaggle/input/competitions/pokemon-tcg-ai-battle/JP_Card_Data.csv"
MY_NAME = "Yuka,Ota"
```

3. 表示を軽くしたい場合は、次の値を小さくします。

```python
MAX_DISPLAY_BATTLES = 1
SHOW_GRAPHS = True
SHOW_DECK = True
```

4. 自分の山札の正確な中身をLEGALモデルにも入れたい場合だけ、次を `True` にします。通常は `False` のままでOKです。

```python
LEGAL_INCLUDE_MY_DECK_CONTENT = False
```

5. 上から順番にセルを実行します。最後に、ORACLEモデルとLEGALモデルのFeature Importanceが表示されます。

### 見方の目安

- ORACLEで `opp_deck_*` や `opp_hand_*` が上位に出る場合  
  → 相手の非公開情報が勝敗予測に効いています。これは特権情報ありの分析結果です。

- LEGALで `hand_diff_*`、`board_ex_*`、`bench_*`、`prize_diff_*` が上位に出る場合  
  → 実戦で見える情報から形勢を読めている可能性があります。

- `prize_diff_opp_minus_my` は勝敗にかなり近い特徴量なので、勝率予測では強く出やすいです。カードやリソースの純粋な影響を見たいときは、サイド差を抜いた分析も検討してください。

<!-- notebook cell 3 -->

## Feature importance: `ORACLE_privileged`

ORACLE model は、通常の実戦では見えない情報も含めた神視点モデルです。  
相手の手札・相手の山札・自分の山札の正確な中身などを使っているため、分析用には便利ですが、そのまま実戦エージェントには使えません。

`gain` は LightGBM がその特徴量によってどれだけ損失を改善したか、`split` は分岐に使われた回数です。

### Top features

| feature | gain | split | group |
|---|---:|---:|---|
| prize_diff_opp_minus_my | 8845.64 | 10 | prize |
| my_deck_ex_count | 4546.49 | 6 | my_deck_exact |
| opp_deck_energy_total | 2103.56 | 9 | opp_deck_hidden |
| opp_deck_ex_count | 1200.09 | 7 | opp_deck_hidden |
| my_deck_stadium | 978.79 | 6 | my_deck_exact |
| opp_deck_trainer_total | 859.67 | 9 | opp_deck_hidden |
| opp_deck_ace_spec_count | 840.23 | 4 | opp_deck_hidden |
| hand_diff_my_minus_opp | 819.68 | 1 | hand_count |
| opp_deck | 778.78 | 5 | deck_count |
| opp_hand_ace_spec_count | 766.49 | 5 | opp_hand_hidden |
| opp_active_ex_total_turns_so_far | 766.07 | 5 | active_public |
| my_hand | 752.88 | 7 | hand_count |
| opp_deck_supporter | 666.85 | 6 | opp_deck_hidden |
| opp_bench_basic_pokemon | 661.15 | 7 | bench_public |
| opp_deck_special_energy | 604.89 | 2 | opp_deck_hidden |
| my_deck_basic_energy | 589.57 | 6 | my_deck_exact |
| my_hand_item | 582.69 | 4 | my_hand |
| my_deck_ace_spec_count | 541.69 | 3 | my_deck_exact |
| my_deck_item | 526.01 | 5 | my_deck_exact |
| opp_deck_basic_energy | 507.48 | 3 | opp_deck_hidden |
| opp_deck_item | 469.43 | 5 | opp_deck_hidden |
| opp_deck_other_pokemon | 387.65 | 4 | opp_deck_hidden |
| opp_hand_ex_count | 376.88 | 4 | opp_hand_hidden |
| opp_deck_stadium | 307.56 | 3 | opp_deck_hidden |
| opp_hand_stage1_pokemon | 282.05 | 3 | opp_hand_hidden |
| opp_hand_basic_pokemon | 265.58 | 3 | opp_hand_hidden |
| board_ex_diff_my_minus_opp | 263.17 | 2 | ex_public |
| my_deck_supporter | 246.85 | 3 | my_deck_exact |
| my_hand_stage1_pokemon | 237.72 | 2 | my_hand |
| opp_hand_pokemon_total | 224.96 | 3 | opp_hand_hidden |

---

## Group importance: `ORACLE_privileged`

| group | gain |
|---|---:|
| prize | 8900.99 |
| opp_deck_hidden | 8077.43 |
| my_deck_exact | 7820.19 |
| opp_hand_hidden | 2198.60 |
| hand_count | 1678.87 |
| my_hand | 1351.87 |
| bench_public | 991.21 |
| deck_count | 928.12 |
| active_public | 796.45 |
| ex_public | 263.17 |
| turn | 0.00 |

### 読み方メモ

この結果では、`prize` が最も強く効いています。  
特に `prize_diff_opp_minus_my` の gain が非常に大きく、サイド差が勝率予測において中心的な情報になっています。

LEGAL model と大きく違うのは、`opp_deck_hidden` と `my_deck_exact` の重要度がかなり高いことです。  
つまり ORACLE model は、相手の山札の中身や自分の山札の正確な構成をかなり強く利用しています。

`opp_deck_energy_total`、`opp_deck_ex_count`、`opp_deck_trainer_total`、`opp_deck_ace_spec_count` などが上位に来ているため、相手のデッキタイプ・残りリソース・勝ち筋を直接読める情報が強く効いていると考えられます。

また、`opp_hand_hidden` も一定以上効いています。  
`opp_hand_ace_spec_count`、`opp_hand_ex_count`、`opp_hand_stage1_pokemon` などから、相手の手札の中身も勝率予測に使われています。

一方で、`turn` は gain が 0 なので、このモデルでは単純なターン数そのものはほとんど使われていません。  
ターン数よりも、サイド差・山札内容・手札内容・盤面状態のほうが直接的に勝率を説明している可能性があります。

### LEGAL との違い

LEGAL model は実戦で見える情報を中心にしているため、`prize`、`hand_count`、`bench_public`、`my_hand` などが重要でした。

一方で ORACLE model は、`opp_deck_hidden` や `opp_hand_hidden` が大きく効いています。  
これは、相手の非公開情報が見えると勝率予測の精度が大きく上がることを示しています。

そのため、ORACLE は分析用、LEGAL は実戦用として分けて見るのがよさそうです。

<!-- notebook cell 4 -->

## Feature importance: `LEGAL_observable`

LEGAL model が実戦中に観測できる情報だけを使った場合の特徴量重要度です。  
`gain` は LightGBM がその特徴量によってどれだけ損失を改善したか、`split` は分岐に使われた回数です。

### Top features

| feature | gain | split | group |
|---|---:|---:|---|
| prize_diff_opp_minus_my | 6498.21 | 8 | prize |
| hand_diff_my_minus_opp | 3654.03 | 6 | hand_count |
| board_ex_diff_my_minus_opp | 933.64 | 4 | ex_public |
| opp_bench_pokemon_total | 817.87 | 11 | bench_public |
| deck_diff_my_minus_opp | 704.65 | 7 | deck_count |
| my_hand_stage1_pokemon | 536.50 | 8 | my_hand |
| opp_bench_basic_pokemon | 472.67 | 7 | bench_public |
| my_hand | 447.22 | 5 | hand_count |
| opp_deck | 437.40 | 8 | deck_count |
| my_bench_stage1_pokemon | 400.29 | 5 | bench_public |
| opp_active_ex_run_turns | 269.05 | 3 | active_public |
| my_hand_known_card_count | 261.37 | 2 | my_hand |
| my_active_ex_total_turns_so_far | 223.79 | 2 | active_public |
| opp_board_ex_count | 218.26 | 3 | ex_public |
| my_hand_item | 202.13 | 4 | my_hand |
| my_hand_stadium | 188.39 | 4 | my_hand |
| my_prizes | 181.53 | 2 | prize |
| my_hand_basic_energy | 181.26 | 2 | my_hand |
| opp_bench_stage1_pokemon | 173.23 | 2 | bench_public |
| opp_bench_stage2_pokemon | 172.21 | 1 | bench_public |
| opp_active_stage1_pokemon | 168.64 | 2 | active_public |
| my_deck | 160.90 | 2 | deck_count |
| opp_active_ex_total_turns_so_far | 144.44 | 4 | active_public |
| opp_prizes | 134.86 | 2 | prize |
| my_hand_special_energy | 132.48 | 3 | my_hand |
| opp_active_basic_pokemon | 125.92 | 1 | active_public |
| opp_hand | 117.74 | 2 | hand_count |
| my_hand_trainer_total | 95.84 | 2 | my_hand |
| my_hand_pokemon_total | 88.44 | 2 | my_hand |
| my_hand_basic_pokemon | 75.03 | 1 | my_hand |

---

## Group importance: `LEGAL_observable`

| group | gain |
|---|---:|
| prize | 6814.60 |
| hand_count | 4218.99 |
| bench_public | 2103.75 |
| my_hand | 1797.95 |
| deck_count | 1302.95 |
| ex_public | 1151.90 |
| active_public | 953.77 |
| turn | 51.66 |

### 読み方メモ

この結果では、最も効いているのは `prize` 系の特徴量です。  
特に `prize_diff_opp_minus_my` の gain が大きく、サイド差が勝率予測に強く効いていることが分かります。

次に `hand_count` 系も重要です。  
`hand_diff_my_minus_opp` や `my_hand` / `opp_hand` などから、手札枚数の差がゲーム状況の強さをかなり表していると考えられます。

また、`bench_public`、`ex_public`、`active_public` も一定以上効いています。  
これは、ベンチの展開状況、ex ポケモンの有無、バトル場の状態などの公開情報が、LEGAL モデルでも勝率予測に有効であることを示しています。

一方で `turn` の gain は小さめなので、単純なターン数そのものよりも、サイド差・手札差・盤面情報のほうが直接的に効いている可能性があります。

<!-- notebook cell 5 -->

#### 補足(supplement)
I propose you would add these feature values
1. effect text tags
2. max_damage
3. max_dpe
4. CostTotal / min_attack_cost
5. total_hp / active_hp
6. mulligan risk
