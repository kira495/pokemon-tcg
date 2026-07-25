# Pokémon TCG Deck Transformer Inference

> Extracted from `yukaika__pok-mon-tcg-deck-transformer-inference.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG Deck Transformer Inference

v11: fixed rules/category 機能を残したまま、2デッキ一括 ACE SPEC 代替推論を追加。
- https://www.kaggle.com/code/yukaika/pok-mon-tcg-deck-transformer-training

### 概要

Training notebook が保存した artifact を読み込み、以下を行います。

- 59枚や20枚などの部分デッキから **次カード候補** を出す
- 隠したカードの復元順位を見る
- 隠したカードを禁止して **代替候補** を出す
- 60枚まで補完した複数候補を **ルールスコア + 勝率モデル** でrerankする

`JP_Card_Data.csv` がある場合は、手入力デッキの解決・予測結果表示を日本語名で行えます。


この版は、推論用artifactをKaggle inputから読むだけでなく、必要なら kagglehub から取得できます。

### Abstract
The training notebook loads saved artifacts and performs the following operations:

- Generates **next card suggestions** from partial decks (e.g., 59-card or 20-card subsets)
- Evaluates the ranking of hidden cards when restored
- Bans hidden cards and generates **alternative suggestions**
- Reranks multiple candidate suggestions up to 60 cards using a **rule-based scoring + win probability model**

If `JP_Card_Data.csv` is available, it enables name display in Japanese for both solved hand decks and prediction results.


This version not only reads inference artifacts from Kaggle input but also retrieves them from kagglehub if necessary.

refer to https://engineering.dena.com/blog/2020/10/deck-transformer/

<!-- notebook cell 5 -->

## 3. カード検索・日本語名解決

`JP_Card_Data.csv` が見つかる場合は、日本語名・エキスパンション・コレクション番号から直接 Card ID を解決します。  
見つからない場合でも、artifact 内の `card_meta.csv` と簡易 alias で可能な範囲を解決します。

<!-- notebook cell 7 -->

## 4. 次カード候補・補完・rerank

<!-- notebook cell 9 -->

## 5. 例: アンフェアスタンプを隠して候補を見る

下の `DECK_ITEMS` は、ユーザーが貼ってくれた日本語デッキリストを例として入れています。解決できないカードがあれば `JP_ALIAS` を追加するか、Card IDで直接指定してください。

<!-- notebook cell 15 -->

## 6. 追加: v8機能を残したまま、2つのデッキを一括推論

ここから下は追加セルです。上の v8 の単体推論・legal mask・category候補・one-slot rerank・40枚→60枚補完例は消していません。

- Festival / Applin / Rillaboom deck: アンフェアスタンプを隠す
- Alakazam / Psychic deck: リッチエネルギーを隠す

`DECK_CASES` に追加すれば、他のデッキも同じ形式で比較できます。
