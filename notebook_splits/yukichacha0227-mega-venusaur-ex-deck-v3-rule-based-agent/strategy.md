# Mega Venusaur ex Deck V3: Controlled Healing Loop & Zarude Tech Agent

> Extracted from `yukichacha0227__mega-venusaur-ex-deck-v3-rule-based-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Venusaur ex Deck V3: Controlled Healing Loop & Zarude Tech Agent
 
 このNotebookは、Kaggle提出用の `deck.csv`、`main.py`、`submission.tar.gz` を生成するためのV3版Notebookです。
 
 V3では、ザルード2枚入りの草デッキ構成を維持しながら、メガフシギバナexの特性を「回復ループに必要な局面だけ使う」方針として整理します。最優先はValid Submissionであり、自己学習や外部API依存は含めません。

<!-- notebook cell 2 -->

## V3 Deck List
 
 `deck.csv` はカードIDを1行1枚で合計60行にします。V3のデッキはV2のザルード2枚入り構成を維持します。
 
 - Basic Grass Energy ID 1 x12
 - Bulbasaur ID 650 x4
 - Ivysaur ID 651 x4
 - Mega Venusaur ex ID 652 x3
 - Meowth ex ID 1071 x1
 - Zarude ID 178 x2
 - Teal Mask Ogerpon ex ID 96 x4
 - Precious Carry ID 1126 x1
 - Pokegear 3.0 ID 1122 x4
 - Bug Catching Set ID 1094 x4
 - Ultra Ball ID 1121 x4
 - Pokemon Switch ID 1123 x3
 - Mitsuru's Consideration ID 1229 x4
 - Lillie's Determination ID 1227 x4
 - Boss's Orders ID 1182 x2
 - Vitality Forest ID 1261 x4

<!-- notebook cell 3 -->

## V3 Strategy Concept
 
 V3の基本思想は、メガフシギバナexを主軸にし、オーガポンみどりのめんexで草エネルギーを盤面に増やし、ザルードを条件付きのサブアタッカーとして扱うことです。
 
 最重要の追加方針は、メガフシギバナexの特性を常時使わせないことです。手札にミツルの思いやりがあり、バトル場のメガフシギバナexがダメージを受けていて、かつエネルギーが付いている場合だけ、回復ループを最優先します。
 
 意図する流れは、先にバトル場のメガフシギバナexからエネルギーを逃がし、ミツルの思いやりで回復し、その後にエネルギーを4つ戻して攻撃することです。CABTでは1選択ずつ回答するため、この処理は一つの巨大な命令ではなく、状況別スコアリングとして実装します。

<!-- notebook cell 4 -->

## Create `deck.csv`
 
 このセルはV3デッキリストを `/kaggle/working/deck.csv` に書き出します。提出時は `main.py` と同じ階層に置かれている必要があります。
 
 `deck.csv` と `main.py` 内の埋め込みデッキは常に同じ60枚構成にしてください。

<!-- notebook cell 6 -->

## Validate `deck.csv`
 
 このセルでは、`deck.csv` が空行を除いてちょうど60行か、期待するカード枚数と一致するかを確認します。ここで失敗する場合は提出前に必ず修正します。

<!-- notebook cell 8 -->

## Write `main.py`
 
 このセルは提出用エージェント `main.py` を生成します。V3のエージェントは自己学習モデルではなく、合法手をスコアリングして選ぶルールベースAIです。
 
 メガフシギバナexの特性は、回復ループ開始条件または回復後の再加速条件を満たす場合だけ高く評価し、それ以外では無限付け替えを避けるため低く扱います。

<!-- notebook cell 10 -->

## Build `submission.tar.gz`
 
 このセルは提出物 `submission.tar.gz` を作成します。提出tarには `main.py`、`deck.csv`、`cg/` だけを入れます。Notebook、画像、Markdown、チェックポイント、キャッシュは含めません。

<!-- notebook cell 12 -->

## Archive Check
 
 このセルで `submission.tar.gz` の中身を確認します。最上位に `main.py`、`deck.csv`、`cg/` があり、余計な親フォルダが入っていないことを確認します。

<!-- notebook cell 14 -->

## Submission Notes for V3
 
 - Kaggleへ提出するのは `submission.tar.gz` のみです。
 - 説明用画像 `venusaur_deck_v1.jpg` は提出物に含めません。
 - `deck.csv` は必ず60行にします。
 - `main.py` は外部API、Webアクセス、LLM推論に依存しません。
 - Valid Submission確認後に、対戦ログを使ったオフラインのヒューリスティック重み調整を検討します。
