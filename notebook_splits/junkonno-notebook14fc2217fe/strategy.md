# Junkonno  Notebook14Fc2217Fe

> Extracted from `junkonno__notebook14fc2217fe.ipynb`. Notebook outputs and executable code are excluded.

_This notebook contains no Markdown narrative cells. The material below was recovered from code comments and docstrings._

## Recovered code annotations

### Code cell 1

deck.csvの読み込み

最初期はデッキのリストを返す

選択できる最小・最大数（安全策としてデフォルト1）

1つも選択肢がない場合は空リストを返す

### Code cell 2

1. main.py を追加

2. 'cg' ライブラリを確実に見つける
input 以下のすべての階層から 'cg' というフォルダを探します

万が一見つからない場合の予備ルート（大文字小文字など）

見つかった最初のパスを使用

3. deck.csv を探して追加
