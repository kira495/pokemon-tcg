# Torusuke  Ptcg Ai Battle Replay Viewer Watch Game

> Extracted from `torusuke__ptcg-ai-battle-replay-viewer-watch-game.py`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

Pokémon TCG AI Battle — 対戦リプレイ観戦ビューア (watch_game)

cabt エンジンで 1 試合を最後まで進め、各決定点での **選んだ行動** と、ターン頭の
**盤面スナップショット**（両者のアクティブ/ベンチの HP・エネ、サイド残数、手札）を
日本語カード名で記録し、ブラウザで 1 手ずつ観戦できる **単一 HTML ビューア** を出力する。
プレイを目で追って改善案を探すための道具。

cg のバトル obs はイベントログ(logs)が空のため、行動は select 内容からデコードし、
ダメージ・KO はサイド残数と HP の差分から読み取る。

────────────────────────────────────────────────────────────────────
このノートブックの動かし方（Kaggle）
────────────────────────────────────────────────────────────────────
1. 右の "Add Input" から **コンペ "pokemon-tcg-ai-battle"** を追加する
   （cg ネイティブライブラリ libcg.so をここから取得する。再配布はしない）。
2. そのまま Run。`/kaggle/working/replay.html` が出力される
   → Output タブからダウンロードし、ブラウザで開くと ◀▶ / 再生 / スライダー /
     矢印キーで盤面・手札を 1 手ずつ観戦できる（単一 HTML・外部依存なし）。

※ デモの対戦は「合法手からランダムに選ぶ」軽量な仮エージェント同士。
   自作エージェントの戦略コードは含めていない（公開しない）。実エージェントで
   観戦したい場合は first_legal/random の代わりに自分の agent(obs)->list[int] を差し込む。

このファイルは元リポジトリ src/watch_game.py を Kaggle 単体実行用に整えたもの。
