# Pokémon TCG Deck Transformer Training

> Extracted from `yukaika__pok-mon-tcg-deck-transformer-training.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG Deck Transformer Training

### 概要

日別 battle JSON からデッキを集めて、以下を学習します。

この版では、通常のnext-card学習に加えて、leave-one-out reconstruction（59枚→隠した1枚）とカテゴリ別mask学習を混ぜています。

1. **Next-card model**: 部分デッキ → 次に入りそうなカード
2. **Win-rate model**: 自分デッキ + 相手デッキ → 勝率
3. 推論用 artifact 保存: inference notebook から読み込める形で保存

`EN_Card_Data.csv` または `JP_Card_Data.csv` からカード属性特徴量を作り、`ID embedding + 属性feature` の hybrid embedding として使います。

表示名だけ日本語にしたい場合は、特徴量は英語CSVのまま、表示辞書だけ `JP_Card_Data.csv` を使う設定にできます。

### Abstract

Collect decks from the daily battle JSON data and train the following models:

This version incorporates both standard next-card prediction training and mixed approaches including leave-one-out reconstruction (using 59 cards → hiding one) and category-based mask training.

1. **Next-card model**: Partial deck → Predict the next likely card
2. **Win-rate model**: Player's deck + Opponent's deck → Predict win probability
3. Save inference artifacts: Store them in a format readable from the inference notebook

Do generate card attribute features from either `EN_Card_Data.csv` or `JP_Card_Data.csv` and use them as hybrid embeddings combining `ID embeddings + attribute features`.

If you wish to display only the Japanese names while keeping the feature data in English CSV format, you can configure the system to use the `JP_Card_Data.csv` display dictionary while maintaining the English feature CSV.

<!-- notebook cell 2 -->



この Notebook は、Pokémon TCG AI Battle の対戦ログからデッキ情報を抽出し、
「この部分デッキに次に入りそうなカード」を予測する小型の Deck Transformer 風モデルを学習します。

This notebook extracts deck information from Pokémon TCG AI Battle logs and trains a small Deck Transformer-style model to predict cards that naturally fit a partial deck.

主な用途は次の通りです。

```text
- 59枚のデッキから、隠した1枚を復元する
  Reconstruct one hidden card from a 59-card partial deck

- 40枚程度の未完成デッキから、残りカード候補を補完する
  Complete a partially built deck, such as 40 cards -> 60 cards

- ACE SPEC / Trainer / Pokémon / Energy など、カテゴリを絞って候補を見る
  Suggest candidates within a specific category, such as ACE SPEC, Trainer, Pokémon, or Energy

- 代替ACE SPEC候補を比較する
  Compare alternative ACE SPEC candidates

- 生成候補を rule_score / win_score / gen_score で並べ替える
  Rerank generated candidates using rule_score, win_score, and gen_score
```

この Notebook は「このカードを入れれば必ず強い」と断定するものではありません。
対戦ログに含まれるデッキ分布、カードの共起関係、カード特徴量、簡易的な勝率モデルを使って、
**デッキに自然に入りそうな候補カードを出すための補助ツール**です。

This notebook does not prove that a suggested card is always stronger.
It should be used as a helper tool that proposes cards likely to fit the deck, based on deck distributions, card co-occurrence patterns, card features, and a lightweight win-rate reranker.

---

## 1. Overall Logic

```mermaid
flowchart TD
    A["Config<br/>設定<br/>date range / model size / task mix"] --> B["Dataset Search<br/>データセット探索<br/>pathlib / os / kagglehub"]

    B --> C["Battle Log Loading<br/>対戦ログ読み込み<br/>json / zipfile / gzip"]
    C --> D["Deck Extraction<br/>デッキ抽出<br/>60-card decks / rewards / player sides"]

    A --> E["Card CSV Loading<br/>カードCSV読み込み<br/>pandas"]
    E --> F["Card Metadata<br/>カードメタ情報<br/>names / category / ACE SPEC / features"]

    F --> G["Card Token Map<br/>カードID-token変換<br/>Card ID ↔ token"]
    D --> H["Deck Pool<br/>学習用デッキ集合<br/>winning_sides / all_unique / high_winrate_unique"]

    H --> I["Mixed Task Sampler<br/>混合タスクサンプラー<br/>random_prefix / leave_one_out / category_mask / short_prefix"]
    G --> I
    F --> I

    I --> J["Next-card Training<br/>次カード予測学習<br/>PyTorch Dataset / DataLoader"]

    J --> K["PrefixNextCardModel<br/>部分デッキモデル<br/>Embedding + Feature Projection + TransformerEncoder"]

    K --> L["Card Logits<br/>全カード候補スコア<br/>CrossEntropyLoss"]
    L --> M["Save next_card_model.pt<br/>次カードモデル保存"]

    D --> N["Win-rate Data<br/>勝率学習データ<br/>my_deck / opp_deck / win label"]
    N --> O["WinRateModel Training<br/>勝率モデル学習<br/>PyTorch BCEWithLogitsLoss"]
    O --> P["Save winrate_model.pt<br/>勝率モデル保存"]

    F --> Q["Save Card Artifacts<br/>カード情報保存<br/>card_meta.csv / card_features.npy"]
    H --> R["Save Deck Artifacts<br/>デッキ情報保存<br/>deck_stats.csv / reference_opponent_decks.json"]

    M --> S["deck_transformer_artifacts.zip<br/>推論用artifact"]
    P --> S
    Q --> S
    R --> S
```

推論側では、学習済み artifact を読み込み、手入力デッキを Card ID に変換します。
その後、モデルの予測確率に legal mask をかけて、ルール違反や目的外の候補を除外します。

During inference, the notebook loads the trained artifacts and resolves manually entered deck cards into Card IDs.
Then it applies a legal mask to remove illegal or unwanted candidates.

```mermaid
flowchart TD
    A["Artifacts<br/>学習済みファイル<br/>model / metadata / features"] --> B["Load Models<br/>モデル復元<br/>torch.load"]
    A --> C["Load Card Metadata<br/>カード情報読み込み<br/>pandas"]
    A --> D["Load Card Features<br/>カード特徴量読み込み<br/>numpy"]

    E["Manual Deck Input<br/>手入力デッキ<br/>Japanese / English names"] --> F["resolve_card<br/>カード名解決<br/>name -> Card ID"]
    C --> F

    F --> G["Partial Deck<br/>部分デッキ<br/>59 cards / 40 cards / etc."]

    G --> H["Next-card Model<br/>次カード予測モデル<br/>p(card | partial deck)"]
    B --> H
    D --> H

    H --> I["Candidate Probabilities<br/>候補カード確率<br/>softmax"]

    I --> J["Legal Mask<br/>ルール制約<br/>same-name 4-copy / ACE SPEC 1-copy / basic energy exception"]
    C --> J

    J --> K{"Inference Mode<br/>推論モード"}

    K --> L["One-slot Rerank<br/>1枚候補列挙<br/>59 cards -> 1 card"]
    K --> M["Autoregressive Completion<br/>逐次補完<br/>40 cards -> 60 cards"]
    K --> N["Category Filter<br/>カテゴリ指定<br/>ACE SPEC / Trainer / Pokémon / Energy"]

    L --> O["Candidate Decks<br/>候補デッキ作成"]
    M --> O
    N --> O

    O --> P["Rerank<br/>並べ替え<br/>gen_score + rule_score + win_score"]

    P --> Q["Output Tables<br/>候補表出力<br/>Card names / probabilities / final_score"]
```

---

## 2. Main Libraries

この Notebook では、主に以下のライブラリを使います。

This notebook mainly uses the following libraries.

| Library                       | 役割 / Role                                                                       |
| ----------------------------- | ------------------------------------------------------------------------------- |
| `os`                          | ファイル・環境変数操作 / file and environment handling                                     |
| `pathlib`                     | Kaggle input / working directory の探索 / path handling and directory search       |
| `json`                        | battle log の読み込み / battle log parsing                                           |
| `zipfile`                     | `.zip` 形式のログ読み込み / reading zipped battle logs                                   |
| `gzip`                        | `.json.gz` 形式のログ読み込み / reading gzipped JSON logs                                |
| `shutil`                      | artifact のコピー・展開補助 / copying and managing artifact files                        |
| `time`                        | 実行時間ログ / runtime logging                                                        |
| `math`                        | score計算・log計算 / numerical scoring and log calculations                          |
| `random`                      | Python側の乱数制御 / Python random seed control                                       |
| `collections.Counter`         | デッキ内カード枚数の集計 / counting cards in decks                                          |
| `collections.defaultdict`     | デッキ統計・集計処理 / deck statistics and grouping                                       |
| `numpy`                       | card feature 配列、固定長配列、乱数処理 / card feature arrays, fixed-length arrays, sampling |
| `pandas`                      | CSV読み込み、metadata作成、結果表表示 / CSV loading, metadata construction, table display    |
| `torch`                       | モデル学習・推論 / model learning and inference                                         |
| `torch.nn`                    | Embedding / TransformerEncoder / Linear などの層 / neural network layers            |
| `torch.nn.functional`         | loss・activationなどの関数 / loss and activation functions                            |
| `torch.utils.data.Dataset`    | 学習サンプル生成 / training sample dataset                                              |
| `torch.utils.data.DataLoader` | batch化・shuffle・並列読み込み / batching, shuffling, and data loading                   |
| `kagglehub` optional          | 日別datasetの自動取得 / optional automatic Kaggle dataset download                     |

---

## 3. What the Model Learns

この Notebook では、1種類の学習タスクだけではなく、複数の補完タスクを混ぜて学習します。

This notebook trains the next-card model using a mixture of completion tasks instead of only one task type.

```python
NEXT_CARD_TASK_MIX = {
    "random_prefix": 0.35,
    "leave_one_out": 0.30,
    "category_mask": 0.25,
    "short_prefix": 0.10,
}
```

| Task            | 日本語での意味                                  | English meaning                                          | Useful for                              |
| --------------- | ---------------------------------------- | -------------------------------------------------------- | --------------------------------------- |
| `random_prefix` | ランダムな部分デッキから次カードを予測                      | predict the next card from a random partial deck         | 40枚→60枚補完 / 40-to-60 card completion    |
| `leave_one_out` | 60枚から1枚隠し、残り59枚から復元                      | hide one card and reconstruct it from the other 59 cards | 隠した1枚の復元 / hidden-card reconstruction   |
| `category_mask` | ACE SPEC / Trainer / Pokémon など特定カテゴリを隠す | hide a card from a specific category                     | カテゴリ別候補 / category-specific suggestions |
| `short_prefix`  | 10〜30枚程度の短い部分デッキから補完                     | predict from a short 10-to-30 card prefix                | 未完成デッキ補完 / early-stage deck completion  |

特に `leave_one_out` は、アンフェアスタンプやリッチエネルギーのような1枚採用カードを復元するのに効きます。
一方、`random_prefix` や `short_prefix` は、40枚程度の未完成デッキから残りを補完する用途に効きます。

`leave_one_out` is useful for reconstructing one-copy cards such as Unfair Stamp or Enriching Energy.
`random_prefix` and `short_prefix` are more useful for completing unfinished decks.

---

## 4. Important Parameters

### Date range / 日付範囲

```python
START_DATE = "2026-06-16"
END_DATE   = "2026-06-24"
```

読み込む日別 battle dataset の範囲を指定します。
This controls which daily battle datasets are loaded.

| Change                        | Expected benefit / メリット                                  | Possible downside / デメリット                      |
| ----------------------------- | -------------------------------------------------------- | ---------------------------------------------- |
| 日付範囲を広げる / expand date range  | より多くのデッキ分布を学習できる / learns from more deck distributions   | 読み込み・学習が重くなる / slower loading and training     |
| 新しい日付を追加する / add recent dates | 最新メタに近い候補が出やすい / suggestions may reflect the recent meta | 古いデータとの分布差が出る可能性 / possible distribution shift |

---

### Dataset size limit / 読み込み上限

```python
MAX_JSON_FILES_PER_DATASET = None
MAX_DECK_SIDES_TOTAL = None
```

読み込むログ数・デッキ数の上限です。
These parameters limit the number of JSON files and deck sides.

| Setting            | Meaning / 意味                               |
| ------------------ | ------------------------------------------ |
| `None`             | 全件読む / load all available data             |
| `2000`, `30000` など | 軽量実行用に制限する / limit data for faster testing |

| Change                        | Expected benefit / メリット                                         | Possible downside / デメリット            |
| ----------------------------- | --------------------------------------------------------------- | ------------------------------------ |
| 上限を外す / remove limits         | 学習データが増え、補完精度が上がりやすい / more data can improve completion quality | 実行時間・メモリ使用量が増える / slower and heavier |
| 上限を小さくする / use smaller limits | 動作確認が速い / faster debugging                                      | デッキ分布が偏りやすい / more biased deck pool  |

---

### Deck pool mode / デッキプール選択

```python
NEXT_CARD_DECK_POOL_MODE = "winning_sides"
```

next-card model に使うデッキ集合を指定します。
This controls which decks are used for next-card training.

| Mode                  | Meaning / 意味                                | Pros / メリット                               | Cons / デメリット                           |
| --------------------- | ------------------------------------------- | ----------------------------------------- | -------------------------------------- |
| `all_unique`          | ユニークデッキを広く使う / use unique decks broadly     | 多様性が高い / high diversity                   | 弱いデッキも混ざる / includes weaker decks      |
| `winning_sides`       | 勝った側のデッキを使う / use winning-side decks        | 強そうなデッキに寄る / biased toward stronger decks | 勝敗labelの偏りを受ける / depends on win labels |
| `high_winrate_unique` | 勝率が高いデッキを使う / use high-winrate unique decks | 強い傾向に寄せやすい / stronger deck bias           | データ数が減りやすい / fewer decks               |

通常は `winning_sides` が無難です。
Usually, `winning_sides` is a good default.

---

### Mixed task ratio / 混合タスク比率

```python
NEXT_CARD_TASK_MIX = {
    "random_prefix": 0.35,
    "leave_one_out": 0.30,
    "category_mask": 0.25,
    "short_prefix": 0.10,
}
```

| Increase this   | Expected effect / メリット                                                            | Possible downside / デメリット                                                  |
| --------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `random_prefix` | 40枚→60枚補完に強くなる / improves 40-to-60 completion                                     | 59枚→1枚復元が少し弱くなる / may weaken one-card reconstruction                       |
| `leave_one_out` | 隠した1枚の復元に強くなる / improves hidden-card reconstruction                               | 自由なデッキ生成は少し弱くなる / may reduce free completion quality                       |
| `category_mask` | ACE SPEC / Trainer / Tool などのカテゴリ指定に強くなる / improves category-specific suggestions | 通常のnext-card精度が少し下がる可能性 / may slightly weaken general next-card prediction |
| `short_prefix`  | 未完成デッキ補完に強くなる / improves early-stage deck completion                              | 完成間近の復元精度は少し下がる可能性 / may weaken near-complete reconstruction               |

---

### Training samples and epochs / 学習サンプル数とepoch

```python
TRAIN_SAMPLES_PER_EPOCH = 80000
VALID_SAMPLES_PER_EPOCH = 12000
EPOCHS_NEXT = 8
```

| Change                                           | Expected benefit / メリット                         | Possible downside / デメリット                          |
| ------------------------------------------------ | ----------------------------------------------- | -------------------------------------------------- |
| samples を増やす / increase samples                  | 多くの補完パターンを学習できる / sees more completion patterns | 1 epoch が重くなる / slower epochs                      |
| epochs を増やす / increase epochs                    | 学習が安定しやすい / more stable training                | 過学習・時間増加 / possible overfitting and longer runtime |
| valid samples を増やす / increase validation samples | 評価が安定する / more stable validation metrics        | validation が少し重くなる / slower validation             |

---

### Model size / モデルサイズ

```python
D_MODEL = 160
N_HEAD = 4
N_LAYERS = 3
DROPOUT = 0.12
```

| Parameter  | Meaning / 意味                                                  |
| ---------- | ------------------------------------------------------------- |
| `D_MODEL`  | embedding / Transformer の隠れ次元 / hidden dimension              |
| `N_HEAD`   | self-attention の head 数 / number of attention heads           |
| `N_LAYERS` | TransformerEncoder の層数 / number of Transformer encoder layers |
| `DROPOUT`  | 過学習防止 / regularization against overfitting                    |

| Change                                | Expected benefit / メリット                           | Possible downside / デメリット                        |
| ------------------------------------- | ------------------------------------------------- | ------------------------------------------------ |
| `D_MODEL` を増やす / increase `D_MODEL`   | 表現力が上がる / higher capacity                         | 重くなる、過学習しやすい / slower and more overfitting-prone |
| `N_LAYERS` を増やす / increase `N_LAYERS` | 複雑な共起を拾いやすい / captures more complex co-occurrence | 学習が重くなる / slower training                        |
| `DROPOUT` を増やす / increase `DROPOUT`   | 過学習しにくい / better regularization                   | 学習が弱くなることがある / may underfit                      |

---

### Learning rate / 学習率

```python
LR_NEXT = 1.5e-3
```

| Change               | Expected benefit / メリット       | Possible downside / デメリット      |
| -------------------- | ----------------------------- | ------------------------------ |
| LRを上げる / increase LR | 速く学習する / faster training      | lossが不安定になりやすい / unstable loss |
| LRを下げる / decrease LR | 安定しやすい / more stable training | 収束が遅い / slower convergence     |

---

### Win-rate model / 勝率モデル

```python
TRAIN_WINRATE_MODEL = True
EPOCHS_WIN = 8
N_REFERENCE_OPPONENT_DECKS = 48
```

win-rate model は、候補デッキを代表的な相手デッキに当てたときの勝率を推定する reranker です。
The win-rate model is a reranker that estimates how well a candidate deck performs against reference opponent decks.

| Parameter                    | Meaning / 意味                                          |
| ---------------------------- | ----------------------------------------------------- |
| `EPOCHS_WIN`                 | 勝率モデルの学習epoch / win-rate model training epochs        |
| `N_REFERENCE_OPPONENT_DECKS` | 推論時に比較する代表相手デッキ数 / number of reference opponent decks |

| Change                                                       | Expected benefit / メリット                             | Possible downside / デメリット  |
| ------------------------------------------------------------ | --------------------------------------------------- | -------------------------- |
| `EPOCHS_WIN` を増やす / increase `EPOCHS_WIN`                    | win_scoreが安定しやすい / more stable win_score            | 学習時間が増える / longer training |
| `N_REFERENCE_OPPONENT_DECKS` を増やす / increase reference decks | win_scoreが代表的になりやすい / more representative reranking | 推論が重くなる / slower inference |

現状では `win_score` が候補間で近い値になりやすいので、
最終順位は `gen_score` に強く影響されます。
そのため、win-rate model は「補助的なreranker」として見るのが安全です。

Currently, `win_score` may be similar across candidates, so the final ranking can be strongly influenced by `gen_score`.
It is safer to treat the win-rate model as a supporting reranker rather than a definitive strength evaluator.

---

## 5. Recommended Settings

データを 2026-06-24 まで増やす場合、まずは以下の設定がバランス良いです。

If data up to 2026-06-24 is available, the following settings are a balanced starting point.

```python
START_DATE = "2026-06-16"
END_DATE   = "2026-06-24"

MAX_JSON_FILES_PER_DATASET = None
MAX_DECK_SIDES_TOTAL = None

NEXT_CARD_DECK_POOL_MODE = "winning_sides"

NEXT_CARD_TASK_MIX = {
    "random_prefix": 0.35,
    "leave_one_out": 0.30,
    "category_mask": 0.25,
    "short_prefix": 0.10,
}

TRAIN_SAMPLES_PER_EPOCH = 80000
VALID_SAMPLES_PER_EPOCH = 12000
BATCH_SIZE = 256
EPOCHS_NEXT = 8
LR_NEXT = 1.5e-3

D_MODEL = 160
N_HEAD = 4
N_LAYERS = 3
DROPOUT = 0.12

TRAIN_WINRATE_MODEL = True
EPOCHS_WIN = 8
N_REFERENCE_OPPONENT_DECKS = 48
```

CPUで重い場合は、以下の軽量設定にします。

If CPU runtime is too slow, use the lighter settings below.

```python
D_MODEL = 128
N_LAYERS = 2
TRAIN_SAMPLES_PER_EPOCH = 40000
VALID_SAMPLES_PER_EPOCH = 8000
EPOCHS_NEXT = 6
EPOCHS_WIN = 5
N_REFERENCE_OPPONENT_DECKS = 24
```

---

## 6. How to Read the Output

学習後は、以下を見ると改善しているか判断しやすいです。
After training, the following metrics are useful for checking whether the model improved.

```text
- valid top1 / top5 / top10
- leave-one-out reconstruction top1 / top5 / top10
- ACE SPEC hidden top1 / top3
- 40-card completion candidates
```

1つのデッキだけで判断すると偶然に左右されるため、
最終的には holdout deck に対して複数のカードを隠し、top-k accuracy や recall を見るのが望ましいです。

A single example deck can be noisy.
For a more reliable evaluation, hide cards from multiple holdout decks and measure top-k accuracy or recall.

---

## 7. Limitations

この Notebook は、過去ログから得られるデッキ分布を使って候補を出します。
This notebook suggests candidates based on deck distributions found in historical logs.

そのため、以下の点には注意してください。

```text
- 候補が高順位でも、本当に強いとは限らない
  A high-ranked candidate is not guaranteed to be stronger in real play.

- 学習データに少ないアーキタイプは苦手
  Rare archetypes may be poorly modeled.

- 新カードや新メタへの対応はデータ追加が必要
  New cards or new meta trends require updated data.

- win_score は補助的で、候補間の差が小さい場合がある
  win_score is a supporting signal and may be very similar across candidates.

- 生成候補は、最終的には実戦・シミュレーションで確認するのが安全
  Generated candidates should ideally be tested in actual battles or simulations.
```

この Notebook の推論は、最終判断ではなく、
**デッキ調整の候補を広げるための提案器**として使うのがよいです。

The inference result should be used as a suggestion tool for deck refinement, not as a final decision.

<!-- notebook cell 4 -->

## 1. 日別datasetを探す

親manifest (`date,daily_dataset_slug,daily_dataset_url`) があればそれを使います。無ければ `/kaggle/input` や `/content` 配下の `pokemon-tcg-ai-battle-episodes-YYYY-MM-DD` ディレクトリを直接拾います。

`ENABLE_KAGGLEHUB_DOWNLOAD=True` の場合、見つからない日付は `kaggle/<slug>` として `kagglehub.dataset_download()` を試します。Colabでは Kaggle API 認証が必要なことがあります。

<!-- notebook cell 7 -->

## 2. battle JSONから初期デッキと勝敗を抽出

<!-- notebook cell 9 -->

## 3. カードメタデータと属性feature

<!-- notebook cell 13 -->

## 4. Next-card generator 用デッキ集合

<!-- notebook cell 16 -->

## 5. モデル定義

<!-- notebook cell 18 -->

## 6. Next-card model 学習

<!-- notebook cell 20 -->

## 7. Win-rate model 学習

<!-- notebook cell 22 -->

## 8. 補完・ルールスコア・勝率rerankのデモ

<!-- notebook cell 25 -->

## 9. artifact 保存
