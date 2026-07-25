# PTCG Card List Viewer & Deck Building Tool

> Extracted from `taikimori__ptcg-card-list-viewer-deck-build.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

![image.png](attachment:192201dc-8da6-40e5-8ff4-f803af0c2431.png)

<!-- notebook cell 2 -->

# PTCG Card List Viewer & Deck Building Tool
このツールはカード閲覧・デッキ作成をサポートするものになります。

- 全カードのカードの閲覧ができます。テキスト検索・タイプ・カード種別(たね・サポートなど)でフィルター可能
- カードを選択して、デッキの作成が可能です。カードを選択しつつ、デッキを作成し、csvに落とせます。

カードゲームあるあるですが、環境が進むと上位のデッキが固定化してきます。

そんな中、新しい戦い方(=デッキ)の発見も勝つ上で大事な差別化ポイントになってくると思います。

ただ、1000以上あるPDFを見つつ、デッキを作成するのは時間かかるなと思ったので、カード閲覧・検索~デッキ作成~csvエクスポートまで一つのツールでできるように作成しました。

<!-- notebook cell 3 -->

## Outline
1. Kaggle/input からCSVとPDFを探す
2. HTML生成スクリプトを `/kaggle/working` に書き出す
3. カード画像を抽出してHTMLを生成する
4. HTMLを見る

<!-- notebook cell 5 -->

## Step 1 - Locate the competition files

Kaggleでは dataset のマウント名が環境で少し変わることがあります。固定パスにせず、`/kaggle/input` 以下から必要なファイルを探します。ローカル実行時はこのリポジトリの `data/raw` も見ます。

<!-- notebook cell 7 -->

## Step 2 - Write the viewer generator

このNotebookだけで動くように、カード一覧生成スクリプトを `/kaggle/working/card_list_viewer/card_list.py` に書き出します。通常はこのセルは編集不要です。

<!-- notebook cell 9 -->

## Step 3 - Generate the HTML

PDFからカード画像を抽出して `images/{card_id}.jpg` を作ります。

<!-- notebook cell 11 -->

## Step 4 - Open the viewer

Notebook内にHTMLを表示。KaggleのOutputタブから `card_list_viewer/card_list.html` をダウンロードすれば、単体ファイルでブラウザでも開けます。
