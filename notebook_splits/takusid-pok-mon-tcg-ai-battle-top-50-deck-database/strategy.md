# 🏆 Pokémon TCG AI Battle — Top 50 Deck Database

> Extracted from `takusid__pok-mon-tcg-ai-battle-top-50-deck-database.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🏆 Pokémon TCG AI Battle — Top 50 Deck Database

**The decks actually winning on the leaderboard — as a visual database. / リーダーボード上位のデッキを、見て分かるデータベースに。**

Scouting the meta means reading thousands of replay JSONs. This notebook does that for you: it shows the **Top 50 agents' full 60-card decklists** with card images, an **archetype distribution**, and a **date selector** to watch the meta shift.
（メタ把握には大量のリプレイJSONを読む必要があります。このノートブックが代行し、**上位50体の60枚デッキ**をカード画像つきで表示。**アーキタイプ分布**と**日付切替**でメタの変化も追えます。）

- **Click a deck** → full card grid + archetype notes（デッキをクリック→60枚グリッド＋解説）
- **Click a card** → HP / type / weakness / retreat / attacks（カードをクリック→性能詳細）
- **🌐 English / Japanese** toggle

**Data**: reconstructed from the public **Daily Top Episodes** replays; archetypes auto-classified; images bundled (no external dependency, follows daily updates).
（**データ**: 公開Daily Top Episodesリプレイから再構成／アーキタイプは自動分類／画像同梱・外部依存なし・日次更新に追従）
