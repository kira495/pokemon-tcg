# How big is the first-player advantage?

> Extracted from `jiku0730__first-player-advantage-in-pokemon-tcg.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# How big is the first-player advantage?

**Pokémon TCG AI Battle — EDA notebook**

---

### Overview
Using only the distributed simulator (`cg`) and the sample submission deck, we run many
**mirror matches (identical decks)** with a random policy to measure **whether going first or second wins more often**.
Because both players share the same deck and the same policy, any win-rate gap is attributable purely to *turn order*.

> **Hypothesis**: In most TCGs the first player has an edge. Does it hold even under random play in this engine?

🇯🇵 配布のシミュレータ(`cg`)とサンプルデッキだけを使い、**同一デッキ同士のミラーマッチ**をランダム方策で大量に対戦させ、
**先攻と後攻のどちらが勝ちやすいか**を測ります。両者が同条件なので、勝率の偏りは純粋に *手番の順序* だけに起因します。

<!-- notebook cell 2 -->

## 1. Setup

Auto-locate the `cg` simulator and `deck.csv`. / シミュレータとデッキの場所を自動探索します。

<!-- notebook cell 4 -->

## 2. Random-policy driver

A policy that simply picks `maxCount` random options at every choice.
Start with `battle_start(deck0, deck1)` and keep selecting until the state's `result` (winner index) is decided.
From each observation we record `firstPlayer`, `result`, `turn` count, and the end reason.

🇯🇵 各選択で許される最大枚数 `maxCount` をランダムに選ぶだけの方策。`result`（勝者index）が確定するまで選択を繰り返し、
`firstPlayer`（先攻index）・`result`・`turn`・終了理由を記録します。

<!-- notebook cell 6 -->

## 3. Run many mirror matches

Play the identical deck against itself `N_GAMES` times. The first player is decided by the engine's coin toss,
so it splits roughly 50:50. Increase `N_GAMES` for tighter confidence intervals (2000 games take ~30s).

🇯🇵 同一デッキ同士を `N_GAMES` 回対戦。先攻はコイントスでほぼ50:50に決まります。精度を上げたいときは `N_GAMES` を増やしてください。

<!-- notebook cell 8 -->

## 4. Aggregate / 集計

<!-- notebook cell 10 -->

## 5. Visualization / 可視化

> Plot labels are English-only to avoid CJK tofu with Kaggle's default matplotlib font.
> （図のラベルは英語のみ。Kaggle既定フォントに日本語が無く文字化けするため）

<!-- notebook cell 12 -->

先攻バーが50%ラインを誤差棒込みで超えていれば、**先攻有利が統計的に有意**です。
If the first-player bar clears the 50% line including its error bar, the first-player advantage is statistically significant.

<!-- notebook cell 15 -->

## 6. Conclusion

### Takeaways
- In mirror matches with a random policy (n≈2000), the **first player wins ~53%** of decided games.
  The gap from 50% does not cross zero within the 95% CI — the **first-player advantage is statistically significant**.
- Most random-policy games end by *no active Pokémon* (boards are hard to maintain); prize-out and deck-out are rarer.
- The effect is modest (**~+3 pts**). Stronger policies may amplify the first-turn tempo edge,
  so agent designs may benefit from **turn-order-aware strategies**.

> Reproduce: re-run with different `N_GAMES` / `SEED`; the trend is stable across seeds.

---
### 🇯🇵 まとめ
- 配布デッキのミラーマッチ＋ランダム方策（n≈2000）で **先攻の勝率は約53%**。95%信頼区間でも50%をまたがず、**先攻有利は統計的に有意**。
- 対戦の多くは「バトル場のポケモン不在」で決着（盤面維持に失敗しやすい）。プライズ完取・山札切れは少数。
- 効果は **+3ポイント程度** と穏やか。強い方策ほど先1のテンポ差が効く可能性があり、*手番を前提にした戦略* は検討の価値あり。
