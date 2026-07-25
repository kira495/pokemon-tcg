# [日本語/EN Trans] Replay Viewer & Deck Builder Viewer

> Extracted from `hiro094__en-ptcg-replay-viewer-deck-build-viewer.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# [日本語/EN Trans] Replay Viewer & Deck Builder Viewer 
**ローカル対戦ログのリプレイ可視化Viewer**（`visualize_data()` の JSON をドロップ）と**デッキ作成Viewer**
日本語と英語の切り替えが可能です。

**Step 1:** PDFから画像抽出

**Step 2:** カードDB生成

**Step 3:** HTML生成

**Step 4:** ビュワー表示

<!-- notebook cell 2 -->

## Step 1 — カード画像の抽出

競技データの公式 **`Card_ID List_*.pdf`** から画像を抽出します。

<!-- notebook cell 4 -->

## Step 2 — カードDBの生成

`EN_Card_Data.csv` / `JP_Card_Data.csv` から `cards_db.js`を生成。

<!-- notebook cell 6 -->

## Step 3 — HTMLの作成

<!-- notebook cell 8 -->

## Step 4 — リプレイViewerの表示
ローカル対戦で出力したリプレイ JSON（`visualize_data()` の出力）をパネルにドロップ
※Run Allすると表示された時に画像が読み込まれない場合があるため少し時間を置いて再実行すると画像が表示されるようになります。

<!-- notebook cell 10 -->

## Step 4 — デッキ作成Viewerの表示
Step 2 のカードDBを使用。クリックで追加（右クリックで削除）、種類 / エネルギー / 進化 / 特性 / セット / HP で絞り込み。**Create** で `DECK = [...]`＋`# Decklist` を出力
