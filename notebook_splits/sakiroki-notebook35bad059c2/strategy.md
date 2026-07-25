# Sakiroki  Notebook35Bad059C2

> Extracted from `sakiroki__notebook35bad059c2.ipynb`. Notebook outputs and executable code are excluded.

_This notebook contains no Markdown narrative cells. The material below was recovered from code comments and docstrings._

## Recovered code annotations

### Code cell 1

This Python 3 environment comes with many helpful analytics libraries installed
It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
For example, here's several helpful packages to load

Input data files are available in the read-only "../input/" directory
For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

kagglehub.dataset_download('<owner>/<dataset-slug>')

### Code cell 2

==========================================
0. SDK(cgモジュール)の全自動探索＆パス追加
==========================================

/kaggle/input 以下をすべて探索

cgフォルダの中に api.py があるか確認（本物のSDKか判定）

パスを通したのでインポートを実行

データセット自体が存在しない場合のエラーメッセージ

これ以上進めないので強制終了

==========================================
1. 定数の定義
==========================================

==========================================
2. 関数の定義
==========================================

==========================================
3. 実行と結果の確認
==========================================

デッキの作成と、カードデータベースの構築を行う関数
