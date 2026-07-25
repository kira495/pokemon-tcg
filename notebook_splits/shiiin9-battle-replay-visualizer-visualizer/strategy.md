# 🎮 Pokémon TCG Battle Replay Visualizer v2 / バトルリプレイ ビジュアライザー v2

> Extracted from `shiiin9__battle-replay-visualizer-visualizer.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🎮 Pokémon TCG Battle Replay Visualizer v2 / バトルリプレイ ビジュアライザー v2

![demo](https://files.catbox.moe/mugtew.gif)

> **Note:** As someone new to both Kaggle and Pokémon TCG, there may be mistakes or misunderstandings. Feel free to leave a comment if you notice anything! 🙏
>
> **はじめに：** Kaggle もポケカも初めてで至らない点が多いかと思いますが, ご了承いただけますと幸いです. 気になる点があればお気軽にコメントください 🙏

An interactive, step-by-step battle replay viewer for the **[Pokémon TCG AI](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle)** competition. Run all cells to generate a fully interactive HTML replay — inspect every card, watch each decision, and understand why your agent won or lost.

**[Pokémon TCG AI](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle)** コンペ向けのインタラクティブなバトルリプレイ表示ツールです. セルを全て実行すると対戦を1ステップずつ確認できる HTML が生成されます.

---

## ✨ Features / 機能一覧

| Feature | Description |
|---|---|
| ▶ / ⏸ Playback | Step through manually or auto-play at adjustable speed |
| 🃏 Card detail panel | Click any card to see its HP, type, attacks, energy costs, and effects |
| 🔧 Tool cards | Pokémon tools are shown attached to their Pokémon — click to see the effect |
| 🗑️ Discard viewer | Click the discard pile counter to browse every discarded card |
| 🌐 EN / 日本語 | Toggle between English and Japanese card names and UI at any time |
| 📥 Full-screen export | Download `replay.html` from the Output tab and open it in your browser |
| 📂 Episode replay | Load a match JSON from the competition to visualise your actual games |
| 🆚 **Play vs AI** | **Fork & Run** to play a game against the AI yourself (interactive) |
| 📊 **AI Decision panel** | Each option a score-exposing agent (e.g. the rule-based sample) considered, sorted by score |
| 📈 **Evaluation chart** | Shogi-style heuristic eval graph from your `board_eval()` — click to jump to any step |
| 🖨️ **Debug output** | `print()` inside your agent and the output appears in the replay |

| 機能 | 説明 |
|---|---|
| ▶ / ⏸ 再生 | 手動でコマ送り, またはオートプレイ（速度調整可） |
| 🃏 カード詳細パネル | カードをクリックすると HP・タイプ・技・エネルギーコストを表示 |
| 🔧 道具カード | ポケモンに装備されている道具もまとめて確認できる |
| 🗑️ トラッシュ | トラッシュの枚数をクリックすると中身を一覧表示 |
| 🌐 EN / 日本語 | ボタン1つで言語切り替え |
| 📥 フルスクリーン表示 | Output タブから `replay.html` をダウンロードしてブラウザで開くと快適 |
| 📂 エピソード読み込み | コンペの対戦ログ JSON を読み込んで実際の試合をビジュアライズ |
| 🆚 **AIと対戦** | **Fork して実行**すると, 自分でAIと対戦できます（インタラクティブ） |
| 📊 **AI判断パネル** | スコアを公開するエージェント（例: ルールベースのサンプル）が考えた各選択肢をスコア順に表示 |
| 📈 **評価値グラフ** | あなたの `board_eval()` による将棋所風ヒューリスティック評価 — クリックで任意ステップへ |
| 🖨️ **デバッグ出力** | エージェント内で `print()` した内容がリプレイに表示されます |

---

## 🕹️ Viewer Controls / 操作方法

| Control | Action |
|---|---|
| **◀ Prev** / **Next ▶** | Move one step backward or forward |
| **⏮ First** / **Last ⏭** | Jump to the start or end of the game |
| **▶ Play** / **⏸ Pause** | Auto-advance through steps |
| **Speed slider** | Control playback speed (steps per second) |
| **Step slider** | Drag to jump to any point in the game |
| **Click eval chart** | Jump directly to that step in the game |
| **Click any card** | Open its detail in the right panel |
| **Click discard counter** | Browse the discard pile |
| **EN / 日本語 button** | Switch language |

| 操作 | 説明 |
|---|---|
| **◀ Prev** / **Next ▶** | 1ステップ前後に移動します |
| **⏮ First** / **Last ⏭** | 最初・最後のステップへジャンプします |
| **▶ Play** / **⏸ Pause** | 自動再生のON/OFFを切り替えます |
| **速度スライダー** | 自動再生の速さを調整します |
| **ステップスライダー** | ドラッグして任意のタイミングへ移動できます |
| **評価値グラフをクリック** | そのステップへ直接ジャンプします |
| **カードをクリック** | 右パネルにカード詳細を表示します |
| **トラッシュをクリック** | トラッシュの中身を一覧表示します |
| **EN / 日本語ボタン** | 表示言語を切り替えます |

---

## 🚀 How to Run / 実行手順

1. **Run all cells** — press **Shift+Enter** through each cell, or use *Run All* from the menu
2. The last cell runs a game and displays the replay viewer inline
3. For the best experience, download **`replay.html`** from the **Output** tab and open it locally

> 💡 The inline viewer is slightly constrained by the notebook column width. Opening `replay.html` in a full browser window gives much larger cards and better readability.

1. **セルを上から順に実行してください** — Shift+Enter でセルを送るか, メニューから「Run All」をご選択ください.
2. 最後のセルにリプレイビューアーが表示されます.
3. より快適にご覧いただくには **Output タブ** から `replay.html` をダウンロードし, ブラウザで開いてください.

---

## 🛠️ Customisation / カスタマイズ

### Change the agents / エージェントの変更

Edit the **Run game** cell: / **Run game** セルで変更できます:

```python
AGENT0 = 'random'   # 'random', 'rule', 'mcts', 'ucb'
AGENT1 = 'random'
```

### Use your own agent / ご自身のエージェントを使用する場合

```python
from main import agent as my_agent
agents[0] = lambda obs_dict, deck: my_agent(obs_dict)
```

### Plug in your own evaluation function / 自分の評価関数を差し込む

The evaluation chart uses `board_eval(obs, player_index)` → `float [0, 1]` (a heuristic, **not** a calibrated win probability). Replace its body in the **Run game** cell with your agent's own evaluation and the chart will reflect it:

評価値グラフは `board_eval(obs, player_index)` → `float [0, 1]`（較正された勝率ではなくヒューリスティック）を使います. **Run game** セル内でこの関数の中身をご自身の評価ロジックに置き換えると, グラフに反映されます:

```python
def board_eval(obs, my_index):
    state = obs.current
    if state is None: return 0.5
    if state.result != -1: return 1.0 if state.result == my_index else 0.0
    my_taken = 6 - len(state.players[my_index].prize)
    op_taken = 6 - len(state.players[1 - my_index].prize)
    return max(0.0, min(1.0, 0.5 + (my_taken - op_taken) / 12.0))
```

### Add debug output to the AI Decision panel / AI判断パネルにデバッグ出力を追加

Any `print()` call inside your agent will be captured and shown in the **AI Decision panel**:

エージェント内の `print()` が **AI判断パネル**（左側ログの下）にそのまま表示されます:

```python
class MyAgent:
    def __call__(self, obs_dict, deck):
        print(f"Top option: {best_option}  score={best_score:.0f}")
        return [best_index]
```

---

## 📂 Viewing your own matches / ご自身の試合を確認したい場合

By default the notebook simulates a fresh game. To replay an actual match from the competition:

このノートブックはデフォルトで対戦をその場でシミュレートします. 実際の対戦ログを確認するには:

1. Go to the competition page → **Episodes** tab and download the match JSON
   Kaggle のコンペページ → **Episodes** タブから対戦ログの JSON をダウンロード
2. Click **Add data** in this notebook and upload the JSON file
   ノートブック上部の **Add data** からその JSON をアップロード
3. Set `EPISODE_JSON_PATH` in the last cell to your file path and run it
   最後のセルの `EPISODE_JSON_PATH` にファイルパスを設定して実行

> **Note:** Episode replays do not include AI scores or the eval chart (those are generated during simulation only).
> **注意:** エピソード JSON を読み込む場合, AI判断パネルと評価値グラフは表示されません（シミュレーション時のみ生成されるデータです）.

<!-- notebook cell 9 -->

---

## 🆚 Play against the AI / AIと対戦する

**This is interactive — it needs a running kernel.** Click **Copy & Edit** (Fork)
at the top-right, then **Run All**. You play one side; an AI plays the other.
Click a button to make your move; the board above is the full replay viewer, so
you can scrub back through the game so far at any time.

**これはインタラクティブ機能です（カーネルの実行が必要）。** 右上の **Copy & Edit**
（Fork）→ **Run All** で動きます. あなたが一方を操作し, もう一方をAIが担当します.
ボタンを押して手を選んでください. 上の盤面はリプレイビューアーそのものなので,
ここまでの試合を巻き戻して確認できます.

> Just viewing this page (without running)? The interactive board won't respond —
> only a live kernel can drive the engine. Fork & Run to play.
>
> このページを閲覧しているだけの場合, 盤面は反応しません（エンジンを動かす
> ライブカーネルが必要です）. Fork して実行すると遊べます.

```python
HUMAN_INDEX = 0      # 0 = you are Player 1
OPPONENT    = 'rule' # 'random', 'rule', 'mcts', 'ucb'
# Or bring your own agent — see OPPONENT_AGENT in the cell below.
```
