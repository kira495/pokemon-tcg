# 【PTCG AI Battle】Replay Archetype Analysis(環境デッキ分析)（日本語版）

> Extracted from `smallpond__en-replay-archetype-analysis.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 2 -->

<a id="top"></a>

# 【PTCG AI Battle】Replay Archetype Analysis(環境デッキ分析)（日本語版）

Kaggle The Pokémon Company - PTCG AI Battle Challenge の上位対戦履歴から daily replay JSON、または保存済みCSVを読み込み、カード名を日本語で表示しながら環境分析を行うNotebookです。私が作成したコードを、chatgptを使い、公開用に編集しました。


## 英語版(English Version)について
このコードの別Versionに、英語版のノートブックがあります。 There's an English version of the notebook for this code.

## 準備
https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index を参照し、Add Inputから各日のデータを追加してください。

## このNotebookでできること

- 指定日付・期間の replay JSON を読み込む
- 保存済みCSVにも最新のarchetype分類を再適用する
- カード採用率、archetype使用率、同一60枚デッキ勝率を集計する
- 各archetypeの勝率上位1〜5位デッキをCSV / TXT / PYとして保存する
- archetype別の相性表とヒートマップを作成する
- `その他/不明` に残ったデッキから新archetype候補を探す
- 必要に応じて、勝率上位デッキに紐づく replay action trace を保存する

## 公開ノートブックの更新方針

この公開Notebookを毎日1回実行し、最新のリプレイデータを用いて分析を行っていきます。

分析結果は、リプレイデータの追加や環境の変化に応じて日々変動します。

Version名は以下の形式で管理しています。

* JP-2026-06-26
* EN-2026-06-26
* JP-2026-06-27
* EN-2026-06-27

本Notebookは継続的に更新されるリプレイデータから、環境デッキの分布、勝率、採用カード、デッキ相性などを追跡することを目的としています。

また、環境上位に新たに登場したアーキタイプや、使用率・勝率が大きく変化したデッキを記録し、メタゲームの変遷を継続的に観察することを目指しています。

## コピー＆エディットする際に変更する場所

基本的に **[1. 設定](#section-1)** のコードセルだけ変更すれば回せるようにしてあります。特に `ANALYSIS_MODE`、`DATE_START`、`DATE_END`、`DEBUG_MODE` を確認してください。設定セルの直後に、各設定変数の意味を表で表示しています。    

archtypeの分類を変更したい場合はclassify_deck関数を変更してください。この関数は4章の2つ目のセルにあり、viewerではhideせずに表示しています。    

<a id="toc"></a>

## 目次

- [1. 設定](#section-1)  
  入力データ、分析期間、出力先、debug条件、集計条件を指定します。主な出力は、設定変数の解説表です。
- [2. カードマスタと共通関数](#section-2)  
  日本語カード名、カード種別、ACE SPEC判定、進化ライン、同名別IDの扱いを準備します。主な出力は、同名・別IDカードの確認表です。
- [3. 入力ファイルの解決](#section-3)  
  指定日付・期間に対応する daily episode dataset を探し、読み込むJSONを決定します。主な出力は、日付・入力フォルダ確認表です。
- [4. replay JSON / 保存済みCSVの読み込み](#section-4)  
  raw JSONまたは保存済みCSVを読み込み、`matches`、`decklists`、`logs` の3表にそろえます。
- [5. 集計](#section-5)  
  カード採用率、archetype使用率、行動候補別勝率などを集計します。主な出力は、`archetype_usage`、`card_usage`、`strong_actions` です。
- [6. デッキランキングと保存](#section-6)  
  同一60枚デッキ単位で勝率を集計し、各archetypeの上位デッキを保存します。主な出力は、top deck CSV / TXT / PYです。
- [6.5 replay action trace 出力（任意）](#section-6-5)  
  勝率上位デッキと実リプレイ行動を紐づけて保存します。行動ログ分析やBC/RL用データ作成に使います。
- [7. archetype相性](#section-7)  
  自分のarchetype × 相手archetypeの勝率・対戦数を集計します。主な出力は、matchup summaryとheatmapです。
- [8. 新archetype候補](#section-8)  
  `その他/不明` に残ったデッキから、勝率と採用カードに基づいて新archetype候補を抽出します。
- [9. 可視化と出力一覧](#section-9)  
  主要グラフを保存し、作成ファイルの用途を一覧化します。主な出力は、figuresと`output_file_descriptions.csv`です。

<!-- notebook cell 3 -->

<a id="section-1"></a>

## 1. 設定

[目次へ戻る](#toc)

この章では、入力データ、分析期間、出力先、debug条件、集計条件を指定します。  
初見の場合は、まず `ANALYSIS_MODE`、`DATE_START`、`DATE_END`、`DEBUG_MODE` だけ確認すれば動かしやすいです。

- `ANALYSIS_MODE = "raw"`: replay JSON から新しく抽出します。
- `ANALYSIS_MODE = "saved"`: 保存済みCSVを読み込みます。
- `ANALYSIS_MODE = "auto"`: raw JSONがあればraw、なければsavedへ自動で切り替えます。

<!-- notebook cell 6 -->

<a id="section-2"></a>

## 2. カードマスタと共通関数

[目次へ戻る](#toc)

この章では、カードIDと日本語カード名の対応、カード種別、ACE SPEC判定、進化ライン、同名別IDの扱いをまとめます。以降の集計でカード名を読みやすく表示するための土台です。

<!-- notebook cell 8 -->

<a id="section-3"></a>

## 3. 入力ファイルの解決

[目次へ戻る](#toc)

指定した日付・期間に対応する daily replay dataset を探し、処理対象のJSONファイルを決定します。debug時は、ここで読み込むJSON数を制限します。

<!-- notebook cell 10 -->

<a id="section-4"></a>

## 4. replay JSON / 保存済みCSVの読み込み

[目次へ戻る](#toc)

raw replay JSONから抽出する場合でも、保存済みCSVを読み込む場合でも、最終的に `matches` / `decklists` / `logs` の3表へそろえます。

<!-- notebook cell 14 -->

<a id="section-5"></a>

## 5. 集計

[目次へ戻る](#toc)

カード、archetype、行動、対面を集計します。個別カード固定リストに依存しすぎないよう、カード種別や進化ラインも利用します。

<!-- notebook cell 16 -->

<a id="section-6"></a>

## 6. デッキランキングと保存

[目次へ戻る](#toc)

同一60枚デッキを `deck_signature` で識別し、勝率上位を集計します。各archetypeの上位デッキは、Markdownで読みやすく表示し、CSV / TXT / PYとして保存します。

<!-- notebook cell 18 -->

<a id="section-6-5"></a>

## 6.5 replay action trace 出力（任意）

[目次へ戻る](#toc)

勝率上位デッキに紐づく実リプレイ行動ログを保存します。後段の分析・学習に使わない場合は、設定セルで `SAVE_TOP_DECK_ACTION_TRACES = False` にしてください。

<!-- notebook cell 20 -->

<a id="section-7"></a>

## 7. archetype相性

[目次へ戻る](#toc)

行を自分のarchetype、列を相手のarchetypeとして、対面勝率と対戦数を確認します。勝率だけでなく件数も見て、信頼できる相性かを判断します。

<!-- notebook cell 22 -->

<a id="section-8"></a>

## 8. 新archetype候補

[目次へ戻る](#toc)

`その他/不明` に残ったデッキから、汎用カードを除外し、勝率と採用カードの組み合わせを使って新archetype候補を探します。

<!-- notebook cell 24 -->

<a id="section-9"></a>

## 9. 可視化と出力一覧

[目次へ戻る](#toc)

主要なグラフを保存し、最後に保存したファイルの説明表を表示します。公開Notebookでは、生成物の意味が分かるように `output_file_descriptions.csv` も保存します。
