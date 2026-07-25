# Mega Venusaur ex Deck V2: Healing Loop & Zarude Tech Rule-Based Agent

> Extracted from `yukichacha0227__mega-venusaur-ex-deck-v2-rule-based-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Venusaur ex Deck V2: Healing Loop & Zarude Tech Rule-Based Agent

このNotebookは、Kaggle「The Pokémon Company - PTCG AI Battle Challenge Simulation」向けの **Mega Venusaur ex Deck V2** 専用ルールベースエージェントです。

V2では、V1のメガフシギバナex軸を維持しながら、ザルード ID `178` を2枚採用します。目的は、まず安定してValid Submissionを通すこと、そのうえでメガフシギバナexの回復ループとザルードのサブアタッカープランを軽量ヒューリスティックとして反映することです。

このNotebookが生成する提出用ファイルは以下です。

```text
/kaggle/working/main.py
/kaggle/working/deck.csv
/kaggle/working/submission.tar.gz
```

提出するのは必ず `submission.tar.gz` です。

<!-- notebook cell 2 -->

## V2 Deck List

`deck.csv` はカード名ではなく、カードIDを **60行** で記述します。V2では、V1から以下を変更しています。

- 基本草エネルギー: `13`枚から `12`枚へ
- ザルード ID `178`: `2`枚追加
- ポケモンいれかえ ID `1123`: `4`枚から `3`枚へ
- 合計は必ず `60`枚を維持

| Card ID | Card name | Count | Role |
|---:|---|---:|---|
| 1 | 基本【草】エネルギー | 12 | メインエネルギー |
| 650 | フシギダネ | 4 | 進化ラインの起点 |
| 651 | フシギソウ | 4 | メガフシギバナexへの中継 |
| 652 | メガフシギバナex | 3 | メインアタッカー |
| 1071 | ニャースex | 1 | 補助たねポケモン |
| 178 | ザルード | 2 | 特定対面用サブアタッカー |
| 96 | オーガポン みどりのめんex | 4 | 草エネルギー展開の中核 |
| 1126 | プレシャスキャリ | 1 | たねポケモン展開 |
| 1122 | ポケギア3.0 | 4 | サポートアクセス |
| 1094 | むしとりセット | 4 | 草ポケモン・草エネルギーアクセス |
| 1121 | ハイパーボール | 4 | 進化札・必要札サーチ |
| 1123 | ポケモンいれかえ | 3 | 攻撃成立時だけ高評価 |
| 1229 | ミツルの思いやり | 4 | メガフシギバナex回復ループ |
| 1227 | リーリエの決心 | 4 | 盤面形成用ドロー |
| 1182 | ボスの指令 | 2 | 攻撃対象の調整 |
| 1261 | 活力の森 | 4 | フシギダネからの一気進化補助 |

このセルの次のコードで、上記リストを `deck.csv` として書き出します。

<!-- notebook cell 3 -->

## V2 Strategy Concept

V2の基本方針は、メガフシギバナexをメインアタッカーにしつつ、必要な局面でザルードをサブアタッカーとして使うことです。

理想盤面は以下です。

- バトル場: メガフシギバナex
- ベンチ: メガフシギバナex
- ベンチ: オーガポン みどりのめんex
- ベンチ: オーガポン みどりのめんex
- ベンチ: オーガポン みどりのめんex
- ベンチ: 自由枠

序盤は、むしとりセット、オーガポンの特性、ハイパーボール、リーリエの決心を高めに評価します。草エネルギーは早めに盤面へ出してよく、あとからメガフシギバナexの特性で付け替える前提です。

ポケモンいれかえは温存寄りにします。単に理想配置へ近づけるだけの入れ替えは低評価にし、メガフシギバナexの攻撃、ザルードプラン、または明確なテンポ損回避につながる場合だけ高評価にします。

メガフシギバナexがダメージを受けた場合は、メガフシギバナexの特性とミツルの思いやりを高評価にして、エネルギー移動からの回復ループを狙います。

ザルードは通常時の最優先アタッカーではありません。メガフシギバナexが場にいて、オーガポンが2体以上いて、草エネルギー3枚にアクセスできる見込みがある場合に評価を上げます。

<!-- notebook cell 4 -->

## Create `deck.csv`

このセルでは、V2の60枚リストを `deck.csv` に書き出します。

重要な確認点は以下です。

- `deck.csv` は必ず60行
- ザルード ID `178` が2行含まれる
- 基本草エネルギー ID `1` は12行
- ポケモンいれかえ ID `1123` は3行
- `main.py` 内の埋め込みデッキと一致している

このNotebookでは、外部Datasetの `deck.csv` には依存せず、V2リストをNotebook内で明示して提出用 `deck.csv` を生成します。

<!-- notebook cell 6 -->

## Validate `deck.csv`

このセルでは、生成された `deck.csv` を提出前に検証します。

検証内容は以下です。

- 行数が60であること
- V2指定枚数と一致すること
- `JP_Card_Data.csv` が利用できる場合、全カードIDがカードリスト内に存在すること

ここで失敗した場合は、提出tarを作る前にデッキリストを修正してください。

<!-- notebook cell 8 -->

## Write `main.py`

このセルでは、Kaggle提出用のエージェント本体 `main.py` を生成します。

V2の `main.py` では以下を反映しています。

- `ZARUDE = 178` を定数として追加
- V2の60枚デッキを `EMBEDDED_DECK` に反映
- すべての選択は `obs.select.option` の合法手から選ぶ
- `minCount` / `maxCount` を守る
- 例外時も合法手へfallbackする
- オーガポンの草エネルギー展開を高評価
- 活力の森がある進化ラインを高評価
- メガフシギバナexを基本勝ち筋として高評価
- ダメージを受けたメガフシギバナexがいる場合、ミツルの思いやりを高評価
- ザルードプランが成立しそうな場合、ザルード・入れ替え・攻撃を高評価
- 雑なポケモンいれかえは低評価

強いAIよりも、まずValid Submissionとして落ちないことを優先しています。

<!-- notebook cell 10 -->

## Build `submission.tar.gz`

このセルでは、提出用アーカイブ `submission.tar.gz` を作成します。

提出tarの直下は必ず以下の構造にします。

```text
submission.tar.gz
├── main.py
├── deck.csv
└── cg/
    ├── __init__.py
    ├── api.py
    ├── cg.dll
    ├── game.py
    ├── libcg.so
    ├── sim.py
    └── utils.py
```

Notebook内の画像、カード画像、`.ipynb`、`.ipynb_checkpoints`、`__pycache__`、`docs/`、`diffs/` は提出物に含めません。

`cg/` は公式またはコンペ提供のものをそのまま同梱します。不正改変はしません。

<!-- notebook cell 12 -->

## Archive Check

このセルでは、作成した `submission.tar.gz` の中身を確認します。

確認することは以下です。

- `main.py` がtar直下にある
- `deck.csv` がtar直下にある
- `cg/` がtar直下にある
- `deck.csv` がアーカイブ内でも60行である
- 画像、Notebook、キャッシュ、余計な親フォルダが含まれていない

このチェックに通った `submission.tar.gz` だけをKaggleへ提出します。

<!-- notebook cell 14 -->

## Submission Notes for V2

提出するファイルは `submission.tar.gz` のみです。`main.py` 単体や `deck.csv` 単体は提出しません。

提出前チェックリスト:

- `deck.csv` が60行
- ザルード ID `178` が2枚
- 基本草エネルギー ID `1` が12枚
- ポケモンいれかえ ID `1123` が3枚
- `main.py` と `deck.csv` のデッキ内容が一致
- `submission.tar.gz` の直下に `main.py`, `deck.csv`, `cg/` がある
- Notebook画像、説明用画像、`.ipynb`、キャッシュ類がtarに入っていない
- `cg/` を改変していない
- 外部APIやWebアクセスに依存していない

Valid Submissionを確認できたら、次にKaggleログを見て、早すぎるターン終了、ザルード起動条件、ミツル回復ループ、草エネルギー展開の改善に進みます。
