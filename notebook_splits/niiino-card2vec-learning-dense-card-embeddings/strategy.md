# card2vec: Learning Dense Card Embeddings for Pokémon TCG

> Extracted from `niiino__card2vec-learning-dense-card-embeddings.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# card2vec: Learning Dense Card Embeddings for Pokémon TCG
# card2vec: ポケモンTCGのカード埋め込み学習

---

**EN:** This notebook introduces **card2vec**, an AutoEncoder-based approach to represent each Pokémon TCG card as a 64-dimensional dense vector. The goal is to enable reinforcement learning agents to generalize across cards — including cards unseen during training — by encoding their attributes rather than treating them as opaque IDs.

**JP:** このノートブックでは、ポケモンTCGの各カードを64次元の密なベクトルとして表現する **card2vec** を紹介します。カードをIDとして扱うのではなく、属性をエンコードすることで、強化学習エージェントが未学習カードにも対応できるよう汎化性能を高めることが目的です。

---

> ⏱️ **Runtime:** Sections 1–8 complete in under **1 minute on CPU**. Sections 9 and beyond (added based on comments) additionally require parsing battle log data, which may take longer depending on the number of episodes available.  
> ⏱️ **実行時間:** セクション1〜8は **CPUのみで1分以内**に完了します。コメントに基づき追記いたしましたセクション9以降は、バトルログのパースが追加で必要となり、エピソード数によっては時間がかかる場合があります。

> 💬 **I'm relatively new to Kaggle and not very confident in my ML knowledge. If you spot any mistakes or have suggestions, please let me know in the comments — discussion is very welcome!**  
> 💬 **KaggleもMLもまだ勉強中です。設計の判断に自信のない部分も多いので、気になった点や改善のアイデアがあればぜひコメントで教えてください！**

> 🤖 **Note:** This notebook was created with the assistance of [Claude Code](https://claude.ai/code), Anthropic's AI coding agent.  
> 🤖 **注記:** このノートブックは、AnthropicのAIコーディングエージェント [Claude Code](https://claude.ai/code) の支援を受けて作成されました。

---

## Table of Contents / 目次

1. [Motivation / 動機](#motivation)
2. [Data Exploration / データ探索](#data-exploration)
3. [Feature Engineering / 特徴量設計](#feature-engineering)
4. [AutoEncoder Architecture / モデル構造](#model)
5. [Training / 学習](#training)
6. [Embedding Visualization / 埋め込みの可視化](#visualization)
7. [Usage in RL Agent / RLエージェントへの組み込み](#usage)
8. [Conclusion / まとめ](#conclusion)
9. [Improvements: Regularization & Weighted Loss](#v2) *(added based on comments)*
10. [Co-occurrence Embedding / 共起ベース埋め込み](#w2v) *(added based on comments)*
11. [Summary / まとめ（全手法比較）](#summary) *(added based on comments)*

<!-- notebook cell 2 -->

<a id='motivation'></a>
## 1. Motivation / 動機

### EN

In the standard reinforcement learning baseline, each card is identified by its integer ID. This has two major drawbacks:

1. **No generalization to unseen cards.** If a card never appears in training games, the agent has no representation for it at all.
2. **No semantic structure.** Card IDs are arbitrary — ID 42 and ID 43 could be completely unrelated cards, while ID 42 and ID 500 might be strategically similar. The agent cannot exploit these relationships.

**card2vec** addresses both issues by representing each card as a dense vector derived from its actual attributes: HP, type, attack cost, damage, ability keywords, etc. Cards with similar attributes will have similar vectors, allowing the RL agent to transfer knowledge across similar cards.

### JP

標準的なRLベースラインでは、各カードは整数IDで識別されます。これには2つの大きな問題があります：

1. **未学習カードへの汎化不可。** 学習中に一度も登場しなかったカードに対して、エージェントは何の表現も持てません。
2. **意味的な構造がない。** カードIDは任意の番号であり、ID 42とID 43が全く無関係なカードである一方、ID 42とID 500が戦略的に似たカードであることもあります。エージェントはこのような関係を活用できません。

**card2vec** は、HP・タイプ・攻撃コスト・ダメージ・アビリティキーワードなど実際の属性から各カードを密なベクトルとして表現することで、両方の問題を解決します。似た属性を持つカードは似たベクトルを持つため、RLエージェントは類似カード間で知識を転用できます。

<!-- notebook cell 3 -->

## Setup / セットアップ

<!-- notebook cell 5 -->

<a id='data-exploration'></a>
## 2. Data Exploration / データ探索

**EN:** Let's first understand the structure of the card data. The CSV contains one row per move — cards with two attacks appear as two rows with the same Card ID.

**JP:** まずカードデータの構造を確認します。CSVはワザごとに1行となっており、2つのワザを持つカードは同じCard IDで2行存在します。

<!-- notebook cell 9 -->

<a id='feature-engineering'></a>
## 3. Feature Engineering / 特徴量設計

### EN

We encode each card into a **148-dimensional float vector** where all values lie in `[0, 1]`. This makes it compatible with the `BCELoss` used for training the AutoEncoder.

The feature vector is composed of:

| Feature | Dims | Encoding |
|---|---|---|
| Card type (Basic/Stage1/Item/...) | 9 | one-hot |
| Rule (ex / Mega ex / ACE SPEC) | 4 | one-hot |
| Category (Ancient / Future / Tera / ...) | 7 | one-hot |
| HP | 1 | normalized (max=380) |
| Pokémon type | 11 | one-hot + none |
| Weakness | 11 | one-hot + none |
| Retreat cost | 1 | normalized (max=4) |
| Move 1: energy cost | 11 | per-type ratio |
| Move 1: damage | 1 | normalized (max=400) |
| Move 1: effect keywords | 40 | binary |
| Move 2: energy cost | 11 | (zero if no Move 2) |
| Move 2: damage | 1 | |
| Move 2: effect keywords | 40 | |
| **Total** | **148** | |

**Effect text as keywords:** General-purpose text models like BERT do not handle Pokémon TCG-specific vocabulary (damage counters, retreat, bench, etc.) well. Instead, we use the presence/absence of 40 TCG-relevant keywords as binary features, capturing the strategic essence of each effect at low cost.

**Energy cost normalization:** The cost string (e.g. `{R}{R}●`) is converted to per-type counts and divided by the total cost, yielding a normalized ratio of energy composition.

### JP

各カードを **148次元の浮動小数点ベクトル** にエンコードします。全値が `[0, 1]` の範囲に収まるよう設計されており、AutoEncoderの学習に使う `BCELoss` と相性が良い構造です。

**効果テキストのキーワード化:** BERTのような汎用テキストモデルは、ポケモンTCG固有の語彙（ダメカン、にげる、ベンチ等）を十分に理解できません。そこで、TCGに関連する40種類のキーワードの有無をbinary featureとして使います。これにより効果の戦略的な要点を低コストで捉えられます。

**エネルギーコストの正規化:** コスト文字列（例: `{R}{R}●`）を各エネルギータイプのカウントに変換し、合計コストで割ることで「エネルギーの内訳の比率」として正規化します。

<!-- notebook cell 14 -->

<a id='model'></a>
## 4. AutoEncoder Architecture / モデル構造

### EN

The AutoEncoder compresses a 148-dim feature vector into a 64-dim latent vector and reconstructs it back:

```
Input (148) → Linear(148→128) → ReLU → Linear(128→64) → ReLU  →  Latent (64)
                                                                         ↓
Output (148) ← Sigmoid ← Linear(128→148) ← ReLU ← Linear(64→128)
```

- **Sigmoid** on the output ensures all reconstructed values are in `[0, 1]`, matching the input range.
- **BCELoss** (Binary Cross-Entropy) is used as the reconstruction loss. It works well for this mixed binary/continuous feature space.
- **Total parameters: ~55,000** — extremely lightweight; trains in seconds on a MacBook CPU.

### JP

AutoEncoderは148次元の特徴量ベクトルを64次元の潜在ベクトルに圧縮し、再構成します：

- 出力層の **Sigmoid** により再構成値が `[0, 1]` に収まり、入力の範囲と一致します。
- 損失関数には **BCELoss**（Binary Cross-Entropy）を使用。binary/連続値が混在する特徴量空間に適しています。
- **総パラメータ数: 約55,000** — 非常に軽量で、MacBookのCPUで数十秒で学習できます。

<!-- notebook cell 16 -->

<a id='training'></a>
## 5. Training / 学習

**EN:** We train the AutoEncoder to reconstruct the input feature vectors. The encoder part learns to extract the most important information into 64 dimensions.

**JP:** AutoEncoderを入力特徴量ベクトルの再構成で学習します。エンコーダ部分が最も重要な情報を64次元に圧縮することを学習します。

<!-- notebook cell 19 -->

### Saving Embeddings / 埋め込みの保存

**EN:** Embeddings are saved in two formats:
- `embeddings.pt` — `dict[int → Tensor(64,)]`, keyed by card ID
- `embeddings_tensor.pt` — dense `Tensor(1268, 64)` where **row index = card ID**

Note that `embeddings_tensor.pt` has shape `(1268, 64)` — one row larger than the number of unique cards (1267) — because **index 0 is reserved as a null/padding vector** (all zeros). This allows direct O(1) lookup by card ID with no offset arithmetic.

**JP:** 埋め込みを2つの形式で保存します：
- `embeddings.pt` — `dict[int → Tensor(64,)]`、card IDをキーとする辞書形式
- `embeddings_tensor.pt` — dense `Tensor(1268, 64)`、**行インデックス = card ID**

`embeddings_tensor.pt` のshapeは `(1268, 64)` で、ユニークカード数（1267）より1大きい点に注意してください。これは **index 0をnull/paddingベクトル（ゼロベクトル）として予約**しているためです。card_idをそのままインデックスとして使えるO(1)参照が可能になります。

<!-- notebook cell 22 -->

<a id='visualization'></a>
## 6. Embedding Visualization / 埋め込みの可視化

**EN:** We use PCA to project the 64-dim embeddings into 2D and check whether semantically similar cards cluster together.

**JP:** PCAで64次元の埋め込みを2次元に射影し、意味的に似たカードが近くにクラスタリングされるかを確認します。

<!-- notebook cell 26 -->

<a id='usage'></a>
## 7. Usage in RL Agent / RLエージェントへの組み込み

### EN

The saved `embeddings_tensor.pt` can be loaded and used in any RL agent as a **frozen card embedding table**. Since index = card_id, lookup is a single tensor index operation — O(1) with no offset arithmetic.

```python
import torch
import torch.nn as nn

# Load the pre-trained embedding table
c2v = torch.load("embeddings_tensor.pt", map_location="cpu")  # Tensor[1268, 64]

# Look up a card embedding by card_id (int)
emb = c2v[card_id]  # Tensor[64]
```

To use inside a PyTorch model with frozen weights:

```python
class MyRLModel(nn.Module):
    def __init__(self, c2v_tensor: torch.Tensor):
        super().__init__()
        num_cards, emb_dim = c2v_tensor.shape
        self.card2vec = nn.Embedding(num_cards, emb_dim, padding_idx=0)
        self.card2vec.weight = nn.Parameter(c2v_tensor.clone(), requires_grad=False)

    def forward(self, card_ids: torch.Tensor):
        return self.card2vec(card_ids)  # [...] -> [..., 64]
```

Setting `requires_grad=False` keeps the embeddings frozen during RL training, using them as a fixed feature extractor.

### JP

保存された `embeddings_tensor.pt` は、任意のRLエージェントに **凍結済みカード埋め込みテーブル** として読み込んで使用できます。インデックス = card_idのため、参照はテンソルの単純なインデックス操作（O(1)）です。

```python
import torch
import torch.nn as nn

# 事前学習済み埋め込みテーブルを読み込む
c2v = torch.load("embeddings_tensor.pt", map_location="cpu")  # Tensor[1268, 64]

# card_id（整数）でカードの埋め込みを取得
emb = c2v[card_id]  # Tensor[64]
```

PyTorchモデル内で重みを凍結して使う場合：

```python
class MyRLModel(nn.Module):
    def __init__(self, c2v_tensor: torch.Tensor):
        super().__init__()
        num_cards, emb_dim = c2v_tensor.shape
        self.card2vec = nn.Embedding(num_cards, emb_dim, padding_idx=0)
        self.card2vec.weight = nn.Parameter(c2v_tensor.clone(), requires_grad=False)

    def forward(self, card_ids: torch.Tensor):
        return self.card2vec(card_ids)  # [...] -> [..., 64]
```

`requires_grad=False` により、RL学習中も埋め込みは固定されたまま特徴抽出器として機能します。

<!-- notebook cell 28 -->

<a id='conclusion'></a>
## 8. Conclusion / まとめ

### EN

We built **card2vec**, a lightweight AutoEncoder that maps each Pokémon TCG card to a 64-dimensional dense vector based on its game-relevant attributes.

**Key takeaways:**
- **148→64 compression** with BCELoss converges quickly (~55k params, under 1 minute on CPU).
- Cards with similar attributes (same stage, type, move structure) naturally cluster together in embedding space, as confirmed by the PCA and t-SNE visualizations.
- The encoder generalizes to **unseen cards** — any card describable by its attributes gets a meaningful embedding without retraining.
- Embeddings are saved in two formats for flexibility:
  - `embeddings.pt` — `dict[int → Tensor(64,)]` for key-based lookup
  - `embeddings_tensor.pt` — dense `Tensor[1268, 64]` for direct card_id indexing (index 0 = null/padding)

---

💬 **I'm relatively new to Kaggle and not very confident in my ML knowledge. If you have any feedback — whether it's a mistake in the approach, a better architecture, or just thoughts on the embedding strategy — please share it in the comments. Discussion is very welcome!**

### JP

ポケモンTCGの各カードをゲーム上の属性に基づいて64次元の密なベクトルにマッピングする軽量AutoEncoder **card2vec** を構築しました。

**ポイント:**
- BCELossによる148→64圧縮。約55kパラメータ、CPUで1分以内に収束。
- PCAおよびt-SNEの可視化で確認できる通り、似た属性を持つカードが埋め込み空間で自然にクラスタリングされる。
- **未学習カード**への汎化が可能。属性で記述できるカードであれば再学習なしで意味ある埋め込みが得られる。
- 2つの形式で保存し、用途に応じて使い分け可能：
  - `embeddings.pt` — `dict[int → Tensor(64,)]`、キー検索向け
  - `embeddings_tensor.pt` — dense `Tensor[1268, 64]`、card_idを直接インデックスとして使用（index 0 = null/padding）

---

💬 **KaggleもMLもまだ勉強中です。設計の判断に自信のない部分も多いので、気になった点や改善のアイデアがあればぜひコメントで教えてください！**

<!-- notebook cell 29 -->

---

<a id='v2'></a>
## Improvements: Regularization & Weighted Loss

> 💬 **EN:** The following section was added as a follow-up experiment based on feedback received in the comments. Thank you for the great suggestions!
>
> 💬 **JP:** 以下の内容は、コメントでいただいたフィードバックをもとに追加で実験した内容です。有益なアドバイスをありがとうございます！

### EN

Based on feedback received on this notebook, two improvements were made to the original AutoEncoder:

1. **Dropout regularization** — With only ~1,300 training samples, there is room for overfitting: the model might find a compression that perfectly reconstructs the training set but results in a fragmented embedding space. Adding Dropout encourages a smoother latent space.

2. **Weighted loss** — In the original implementation, all 148 feature dimensions are treated equally. This means an error in card type (Basic Pokémon vs. Supporter) has the same penalty as an error in a minor keyword flag. We introduce per-group weights to reflect the strategic importance of each feature group.

   > ⚠️ **Note:** The weights below are set manually based on intuition, which is inherently arbitrary. A more principled approach — such as optimizing weights against RL win rate, or switching to a co-occurrence-based approach inspired by word2vec — would be more objective. This is left as a future improvement.

### JP

このノートブックへのフィードバックをもとに、元のAutoEncoderに2つの改善を加えました：

1. **Dropout正則化** — 訓練サンプルが約1,300件と少ないため、過学習の余地があります。過学習すると埋め込み空間が断片的になる可能性があり、Dropoutを追加することで滑らかな潜在空間を促します。

2. **重み付き損失** — 元の実装では148次元すべてを均等に扱っています。そのためカードタイプ（BasicポケモンかSupporterか）の誤りも、マイナーなキーワードフラグの誤りも同じペナルティになってしまいます。各特徴グループの戦略的重要度を反映した重みを導入します。

   > ⚠️ **注意:** 以下の重みは直感をもとに手動で設定しており、恣意的な部分があります。RLの勝率を指標に最適化する、あるいはword2vecの精神に近い共起ベースのアプローチに切り替えるといった、より客観的な方法が望ましいと考えており、今後の改善課題です。

| Feature group | Dims | Weight | Reason |
|---|---|---|---|
| Card type | 9 | **3.0** | Determines play style entirely |
| Rule (ex / ACE SPEC) | 4 | **2.0** | Major game-rule modifier |
| HP | 1 | **2.0** | Core battle stat |
| Pokémon type | 11 | **2.0** | Type matchup is central |
| Damage (×2 moves) | 2 | **2.0** | Core battle stat |
| Weakness | 11 | **1.5** | Important but secondary |
| Retreat cost | 1 | **1.5** | Tactical relevance |
| Energy cost (×2 moves) | 22 | **1.5** | Deck building constraint |
| Category (Ancient/Tera/…) | 7 | **1.0** | Moderate importance |
| Effect keywords (×2 moves) | 80 | **1.0** | Many dims, each minor |

<!-- notebook cell 37 -->

---

<a id='w2v'></a>
## Co-occurrence Embedding (inspired by word2vec)

> 💬 **EN:** The following section was added as a follow-up experiment based on feedback received in the comments. Thank you for the great suggestions!
>
> 💬 **JP:** 以下の内容は、コメントでいただいたフィードバックをもとに追加で実験した内容です。有益なアドバイスをありがとうございます！

### EN

The AutoEncoder approach encodes cards from their attributes ("cards that look similar → close embeddings"). The co-occurrence approach instead captures **how cards are actually used together**.

Two embeddings are built from battle logs:

1. **Deck embedding** — Cards that appear together in the same deck are embedded close to each other. Captures deck-building synergy.
2. **Combo embedding** — Cards that appear on the field at the same time are embedded close to each other. Captures in-game play patterns.

> ⚠️ **Limitation — fallback space mismatch:** Cards that never appear in battle logs cannot get a co-occurrence embedding. We fall back to the AutoEncoder (v2) embedding for such cards. However, the Word2Vec and AutoEncoder embeddings are trained independently and live in completely different vector spaces (different origin, scale, and orientation). This means similarity comparisons between a Word2Vec card and a fallback card are not meaningful.
>
> In practice, this is unlikely to cause problems in this competition: cards actively used in RL training are drawn from real decks, so they almost always appear in battle logs and receive a proper Word2Vec embedding. Fallback cards are typically low-frequency or newly released cards that rarely appear in games anyway.

### JP

AutoEncoderは「属性が似ているカード → 近い埋め込み」でしたが、共起ベースのアプローチは**実際にどう一緒に使われるか**を捉えます。

バトルログから2種類の埋め込みを構築します：

1. **Deck embedding** — 同じデッキに一緒に採用されるカードを近くに配置。デッキ構築の相性を捉える。
2. **Combo embedding** — 同じゲームでフィールドに同時に出るカードを近くに配置。実戦でのプレイパターンを捉える。

> ⚠️ **制約 — fallbackによる空間の不一致:** バトルログに一度も登場しないカードは共起埋め込みを作れません。そのようなカードにはAutoEncoder（v2）の埋め込みをfallbackとして使用します。ただし、Word2VecとAutoEncoderは独立に学習されており、埋め込み空間（原点・スケール・方向）が全く異なります。そのため、Word2Vecで得たカードとfallbackカードの類似度計算は意味のある値になりません。
>
> 実用上は、このコンペでの影響は限定的と考えられます。RLエージェントが学習に使うカードは実際のデッキから引かれるため、バトルログに登場する可能性が高く、ほぼWord2Vec埋め込みが割り当てられます。fallbackが発生するのは出現頻度の低いカードや新弾カードが主であり、ゲーム中に参照されることはまれです。

<!-- notebook cell 45 -->

---

<a id='summary'></a>
## Summary / まとめ

### EN

This notebook explored three approaches to building card embeddings for Pokémon TCG:

| Approach | Method | Strength | Limitation |
|---|---|---|---|
| **AutoEncoder (v1)** | Reconstruct card attributes (148-dim → 64-dim) | Covers all cards; no battle data needed | Captures only attribute similarity |
| **AutoEncoder (v2)** | v1 + Dropout + weighted loss | Smoother latent space; strategically important features penalized more | Weights are manually tuned |
| **Deck co-occurrence** | Word2Vec on deck card lists (window=30) | Captures deck-building synergy from real games | Cards absent from logs fall back to AutoEncoder |
| **Combo co-occurrence** | Word2Vec on per-player field sequences (window=5) | Captures actual in-game play patterns | Same fallback limitation |

**Saved files:**

| File | Description |
|---|---|
| `embeddings_tensor.pt` | AutoEncoder v1 — `Tensor[N, 64]`, index = card_id |
| `embeddings_tensor_v2.pt` | AutoEncoder v2 — same format |
| `embeddings_tensor_deck.pt` | Deck co-occurrence — same format |
| `embeddings_tensor_combo.pt` | Combo co-occurrence — same format |

All tensors share the same shape and index convention (`row 0 = null/padding`), so they are drop-in replaceable in any RL agent.

> ⚠️ **Note on co-occurrence embeddings:** The Deck and Combo embeddings in this notebook were built from the 2026-06-18 battle log dataset only. For more reliable embeddings, they should be retrained on the full multi-date dataset, which would increase vocabulary coverage and reduce bias toward the meta of a single day.

### JP

このノートブックでは、ポケモンTCGのカード埋め込みを構築する3つのアプローチを検討しました：

| アプローチ | 手法 | 強み | 制約 |
|---|---|---|---|
| **AutoEncoder (v1)** | カード属性を再構成（148次元→64次元） | 全カードに対応；バトルデータ不要 | 属性の類似度のみを反映 |
| **AutoEncoder (v2)** | v1 + Dropout + 重み付き損失 | より滑らかな潜在空間；重要な特徴量に高いペナルティ | 重みは手動チューニング |
| **Deck共起** | デッキ内カードリストでWord2Vec（window=30） | 実ゲームのデッキ構築の相性を反映 | ログ未登場カードはAutoEncoderにフォールバック |
| **Combo共起** | プレイヤーごとのフィールド列でWord2Vec（window=5） | 実戦でのプレイパターンを反映 | 同上 |

**保存ファイル:**

| ファイル | 内容 |
|---|---|
| `embeddings_tensor.pt` | AutoEncoder v1 — `Tensor[N, 64]`、インデックス = card_id |
| `embeddings_tensor_v2.pt` | AutoEncoder v2 — 同形式 |
| `embeddings_tensor_deck.pt` | Deck共起 — 同形式 |
| `embeddings_tensor_combo.pt` | Combo共起 — 同形式 |

全テンソルは同じshapeとインデックス規約（`row 0 = null/padding`）を持つため、RLエージェントで差し替えて比較できます。

> ⚠️ **共起埋め込みについての注意:** このノートブックのDeck・Combo埋め込みは 2026-06-18 のバトルログのみを使用して構築しています。より信頼性の高い埋め込みを得るには、複数日分のデータで再学習する必要があります。データが増えることでボキャブラリのカバレッジが向上し、特定日のメタへの偏りも軽減されます。

---

💬 **EN:** If you have thoughts on which embedding strategy works best in practice, or ideas for further improvements, please share in the comments!

💬 **JP:** どのアプローチが実際に有効か、あるいは改善のアイデアがあれば、ぜひコメントで教えてください！
