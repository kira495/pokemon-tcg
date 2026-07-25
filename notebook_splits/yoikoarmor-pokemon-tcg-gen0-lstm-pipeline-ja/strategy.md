# Pokémon TCG AI Battle: 再現性重視の Gen0 LSTM 提出Pipeline

> Extracted from `yoikoarmor__pokemon-tcg-gen0-lstm-pipeline-ja.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle: 再現性重視の Gen0 LSTM 提出Pipeline

**NN-primary Lucario v61 agent with Ver58 fallback and Cubchoo deck-out guard**

このNotebookでは、Pokémon TCG AI Battle向けの現在の公開用submission packageを、上から順に確認しながら組み立てます。
提出agentの推論経路、artifact検証、deck検証、source hygiene、Kaggle loader対策、submission archive作成までを、できるだけ読みやすくNotebook内にまとめています。

<!-- notebook cell 2 -->

## 0. 学習パイプライン全体像

まず、このagentがどう作られたものなのかを先に置いておきます。  
このNotebookは、下の流れのうち最後の **artifact検証と提出package作成** を再現するものです。

学習そのものは、大きな公開episode datasetとself-play replayを使うため、このNotebookでは再実行しません。

```mermaid
flowchart TD
    A[Public Episode JSON] --> B[Schema Validation]
    B --> C[JSON Cleansing]
    C --> D[A/B Perspective Conversion]
    D --> E[Match-level Split]
    E --> F[Recency / Quality Weighting]
    F --> G[Feature Cache]
    G --> H[Behavior Cloning Teacher]
    H --> I[Gen0 Residual LSTM Policy-Value]
    I --> J[League Self-Play / Local Diagnostics]
    J --> K[Small Safety Patches]
    K --> K1[Ver58 fallback<br/>unsupported / multi-select]
    K --> K2[wall / dragapult<br/>limited tactical overlay]
    K --> K3[Cubchoo deck-out guard]
    K1 --> L[Submission Package]
    K2 --> L
    K3 --> L
    L --> M[Notebook validation<br/>hash / deck / loader / smoke]
    M --> N[submission.tar.gz]

    R[Belief / MCTS / Gen1 Research] -. not used in submitted inference .-> J
```

樹形図として見ると、構造はこのようになります。  
この図では「提出agentの中心がどこか」と「Notebookで再現する範囲」が見えるようにしています。

```text
Gen0 Lucario v61 submission agent
├─ 学習済みNN本体
│  └─ Gen0 Residual LSTM Policy-Value
│     ├─ 主に使う部分: Policy head
│     ├─ 通常single-select局面の合法行動をscore
│     └─ Value headは学習・診断用で、提出推論では直接使わない
│
├─ 学習データ処理
│  ├─ Public Episode JSON
│  ├─ Schema Validation / JSON Cleansing
│  ├─ A/B Perspective Conversion
│  ├─ Match-level Split
│  ├─ Recency / Quality Weighting
│  └─ Feature Cache
│
├─ 提出時の安全装置
│  ├─ Ver58 fallback
│  │  └─ unsupported context / multi-select のみ
│  ├─ Tactical overlay
│  │  └─ wall / dragapult向けの限定補正
│  └─ Cubchoo deck-out guard
│     └─ 相手Cubchoo公開 + 自分の山札が少ない時だけ働く
│
├─ Notebookで再現する部分
│  ├─ Input artifactの存在確認
│  ├─ SHA256 hash確認
│  ├─ Deck 60枚検証
│  ├─ Kaggle loader last-callable check
│  ├─ 軽量import / deck request smoke
│  └─ submission.tar.gz 作成
│
└─ 提出推論には使わない研究branch
   ├─ Opponent Belief Model
   ├─ Information Set MCTS
   ├─ Gen1 Candidate
   └─ MCTS teacher imitation
```

この樹形図の一番上にあるのが提出agent全体です。  
そこから、学習済みNN、安全fallback、Notebookで再現する検証作業、提出には入れていない研究branchへ分けています。

同じ流れを、もう少し作業順に書くとこうです。

```text
Public Episode JSON
  -> Schema Validation
  -> JSON Cleansing
  -> A/B Perspective Conversion
  -> Match-level Split
  -> Recency / Quality Weighting
  -> Feature Cache
  -> Behavior Cloning Teacher
  -> Gen0 Residual LSTM Policy-Value
  -> League Self-Play / Local Diagnostics
  -> Small Safety Patches
       - Ver58 fallback for unsupported or multi-select contexts
       - wall / dragapult limited tactical overlay
       - Cubchoo deck-out guard
  -> Submission Package
  -> Notebook validation
  -> submission.tar.gz
```

図の読み方はシンプルです。

- 左上から右下へ、データが提出packageへ変わっていきます。
- 中心になるのは **Gen0 Residual LSTM Policy** です。
- 通常のsingle-select局面では、このpolicyが合法行動をscoreします。
- Ver58 fallbackやCubchoo guardは、policyを置き換えるものではなく、事故を避けるための小さな安全装置です。
- Belief / MCTS / Gen1 は研究branchとして試していますが、この提出agentの推論時には使いません。

つまり、このNotebookの対象は「純粋なrule agent」ではなく、**NN-primary agentに安全fallbackを足した提出package** です。

<!-- notebook cell 4 -->

## 1. TL;DR

ざっくり言うと、このNotebookは「何を入れると、どんな提出packageができるのか」を確認しやすくするためのものです。

- このNotebookは、再現性重視の提出pipelineを説明し、`/kaggle/working/submission.tar.gz` を作成します。
- 提出agentは **NN-primary** です。通常のsingle-select局面では、事前学習済み **Generation 0 Residual LSTM Policy** が主判断器です。
- Deckは **Lucario v61** です。
- **Ver58 rule logic** は、unsupported context または multi-select context の安全fallbackとしてのみ使用します。
- **Cubchoo deck-out guard** は、相手Cubchoo公開かつ自分の山札が少ないときにだけ働く、限定的な決定論的安全補正です。
- **MCTS / Belief / Gen1** は研究branchとして扱いますが、この提出agentの推論時には使用しません。
- public leaderboard scoreは、Kaggle側のlive rating、対戦相手分布、評価の揺れに依存します。このNotebookから完全に決定論的再現はできません。

<!-- notebook cell 5 -->

## 2. 再現性契約

ここでは、このNotebookで再現できることと、あえて再現しないことを先に分けておきます。重い学習処理まで全部Notebook内で動かすのではなく、提出packageを確実に再構成することを主目的にしています。

| Component | このNotebookで再現するか | Notes |
|---|---:|---|
| Notebook内の説明 | Yes | Notebook内で完結 |
| Artifact hash確認 | Yes | checkpoint / deck / source のhashを確認 |
| Submission package作成 | Yes | `/kaggle/working/submission.tar.gz` を作成 |
| Inference code path | Yes | importとcallable checkを実施 |
| Deck validation | Yes | 60枚deckを確認 |
| Kaggle loader last-callable check | Yes | `agent` が最後のtop-level callableか確認 |
| Smoke test | 条件付き | engine filesがある場合のみ実行。デフォルトでは構造smokeのみ |
| full public episode training | No by default | 公開Notebookで回すには重すぎる |
| full self-play training | No by default | 長時間computeが必要 |
| MCTS / Belief / Gen1 training | No | 研究branchであり、提出agentでは未使用 |
| public leaderboard score | No | live ratingなので決定論的に再現不可 |

full trainingはこのNotebookでは再実行しません。ここでは、学習済みartifactを使って提出packageを再現・検証するところに集中します。

<!-- notebook cell 6 -->

## 公開時の規約・安全性メモ

このNotebookは、Kaggle上で公開共有することを前提にしています。privateなファイルを個別に渡すのではなく、必要なartifactはKaggle Datasetとして添付し、Notebookから検査して使います。

公開前に特に確認する点:

- Kaggle API token、credential、個人情報を含めない
- private replay logや未公開の他参加者コードを含めない
- hidden informationを使った特徴量や説明を含めない
- public scoreを完全再現できる、という表現を避ける
- 学習済みcheckpointは、どの範囲が事前学習済みartifact依存なのかを明記する
- competition提供ファイルやengine binaryをDatasetへ含める場合は、competition rules上の再配布可否を確認する

より安全に公開するなら、competition提供ファイルはKaggle competition inputから参照し、Datasetには自分で作成したsource、deck、checkpoint、metadataだけを置く構成が望ましいです。
現行packageは提出互換性のためにengine周辺ファイルを同梱する形になっています。公開前にこの点はKaggle上のルール本文で確認してください。

<!-- notebook cell 7 -->

## 3. Environment and Determinism Setup

Notebook内の検証とpackage作成の再現性を高めるため、seedを固定します。
ただし、これはKaggleのlive rating scoreを決定論的に再現するものではありません。

<!-- notebook cell 9 -->

## 4. Input Artifacts

必要なartifactはKaggle Datasetとして添付します。Notebook本文に重い重みを直接埋め込むのではなく、NotebookからInput Datasetを検査して使う形です。

このNotebookは Kaggle Input Dataset として、学習済みcheckpoint、deck CSV、submission source template、metadataを受け取る前提です。
パスが異なる場合は、次の `ARTIFACT_ROOT` だけを変更してください。

想定するinput構造:

```text
/kaggle/input/pokemon-tcg-gen0-lstm-cubchoo-agent/
  checkpoint/
    policy.pt
  deck/
    lucario_v61_rank2.csv
  source/
    main.py
    agent.py                  # 実packageに必要な場合
    src/                      # 実packageに必要な場合
    cg/                       # 実packageに必要な場合
    config/                   # 実packageに必要な場合
  metadata/
    manifest.json
    sha256sums.json
```

最小必須ファイルは `policy.pt`, `lucario_v61_rank2.csv`, `source/main.py` です。
実際の提出packageが `src/`, `cg/`, `config/` などを必要とする場合、それらも `source/` 配下に置き、このNotebookで丸ごとコピーします。

<!-- notebook cell 10 -->

### Weight Artifactの説明

`checkpoint/policy.pt` は、提出agentが使用する事前学習済み **Generation 0 Residual LSTM policy/value checkpoint** です。

公開Notebookでの扱い:

- この重みは、通常のsingle-select局面で合法行動をscoreする主判断器として使います。
- checkpointにはpolicy/value architecture互換のtensorが含まれますが、提出推論ではMCTSを実行せず、value headを探索評価器として直接使いません。
- Value headは、学習・診断・研究branchのために存在する成分です。
- Notebook内では、この重みを再学習せず、artifactとしてhash確認・読み込み・提出packageへの配置を行います。
- checkpointにはraw replay JSON、private log、credential、hidden information、ローカル絶対pathは含めない前提です。

つまり、このNotebookで再現するのは「学習済み重みを使った提出packageの構築と安全検証」であり、「重みをゼロから再学習する工程」ではありません。

<!-- notebook cell 13 -->

## 5. Data Pipeline Summary

この公開Notebookでは、raw public/self-play JSONを直接学習に入れません。
提出agentは事前学習済みartifactに依存します。学習時の基本的な処理は、以下のようなpipelineでした。

```text
Raw Episode JSON
  -> Schema Validation
  -> JSON Cleansing
  -> Match A/B Pairing
  -> A/B Perspective Conversion
  -> Result Label Inversion
  -> Match-level Split
  -> Recency / Quality Weighting
  -> Feature Cache
  -> Policy / Value Training
```

リーク防止の基本方針:

- A/B perspectiveを別splitに分けない
- splitはmatch_idまたはepisode_id単位で行う
- 勝敗ラベルは視点ごとに反転する
- 相手手札を見ない
- 実山札順を見ない
- サイド中身を見ない
- 未観測乱数状態を見ない
- 公開情報のみを使う

学習時のdecision weightは、概念的には次の形で正規化します。

```python
per_decision_weight = recency_weight * quality_weight / 2 / trajectory_length
```

`/2` はA/B両視点を使うことでmatch weightが2倍になるのを防ぐためです。  
`/trajectory_length` は長い試合がdecision数だけで過剰に重くなるのを防ぐためです。

<!-- notebook cell 14 -->

## 6. Model Architecture

この提出agentはハイブリッド構成ですが、主判断pathはニューラルネットワークです。
main policyは事前学習済みの **Generation 0 Residual LSTM policy** です。
rule systemは unsupported context または multi-select context のfallbackとしてのみ使用します。

| Module | 提出推論で使用するか | Role |
|---|---:|---|
| Gen0 Residual LSTM Policy | Yes | single-select actionの主スコアラー |
| Lucario v61 deck | Yes | 60枚の提出deck |
| Tactical overlay | Yes | wall / dragapult 向けの限定補正 |
| Cubchoo deck-out guard | Yes | 低山札時の過剰山札圧縮を抑制 |
| Ver58 fallback | Yes | unsupported / multi-select fallback |
| Value head | Not directly | training / diagnostics / research support |
| Belief model | No | research branch only |
| Information Set MCTS | No | research branch only |
| Gen1 candidate | No | not promoted |

```mermaid
flowchart TD
    A[Public + Self-Play Data] --> B[Validation and Cleansing]
    B --> C[A/B Perspective Conversion]
    C --> D[Feature Cache]
    D --> E[Gen0 Residual LSTM Policy-Value]

    E --> F[Submission Agent]

    F --> G{Request Type}
    G -->|Deck request| H[Return Lucario v61 60-card deck]
    G -->|Single-select| I[Gen0 LSTM Policy]
    G -->|Unsupported or multi-select| J[Ver58 Rule Fallback]

    I --> K[Tactical Overlay: wall / dragapult]
    K --> L[Cubchoo Deck-out Guard]
    L --> M[Select Best Legal Action]

    N[Belief / MCTS / Gen1 Research] -. not used in submitted inference .-> F
```

<!-- notebook cell 15 -->

## 7. Inference Logic

提出agentの推論処理は、概念的には次のようになります。

```python
def agent(obs, config):
    if is_deck_request(obs):
        return load_lucario_v61_deck()

    state = parse_public_observation(obs)
    legal_actions = extract_legal_actions(obs)

    if is_unsupported_context(obs) or is_multi_select(obs):
        return ver58_rule_fallback(obs, config)

    logits = gen0_lstm_policy(state, legal_actions)

    if wall_or_dragapult_signal_visible(state):
        logits = apply_tactical_overlay(logits, state, legal_actions)

    if cubchoo_visible(state) and own_deck_count(state) <= 12:
        logits = apply_cubchoo_deckout_guard(logits, state, legal_actions)

    action = select_best_legal_action(logits, legal_actions)

    if not is_legal(action, legal_actions):
        return ver58_rule_fallback(obs, config)

    return action
```

重要な点:

- hidden informationは見ません。
- 相手手札、山札順、サイド中身、未観測乱数状態は使いません。
- 通常のsingle-selectではGen0 LSTM policyが主判断します。
- multi-selectや未対応contextでは、安全性を優先してVer58 fallbackへ戻します。
- neural policyの返却が不正actionになりそうな場合もfallbackします。

<!-- notebook cell 16 -->

## 8. Cubchoo Deck-out Guard

Cubchoo guardは、Cubchoo-control系の試合で一部の負けがprize raceではなくdeck-outによって発生している可能性がある、という診断から追加しました。
このguardはneural policyを置き換えるものではありません。
相手がCubchooを公開し、自分の山札枚数が少ないときだけ、任意の山札圧縮行動やABILITYのscoreを下げます。

| Condition | Required? |
|---|---:|
| Opponent Cubchoo visible | Yes |
| Own deck count <= 12 | Yes |
| Action is optional deck-thinning PLAY or ABILITY | Penalized |
| Normal attack / forced action | Not directly blocked |
| MCTS rollout | Not used |

これは決定論的guardであり、新たに学習したモデルではありません。
明確な負け筋を抑えつつ、NN-primaryのdecision pathをなるべく維持するために入れています。

<!-- notebook cell 17 -->

## 9. Submission Package Assembly

ここから実際に提出用フォルダを作ります。やっていることはシンプルで、source templateをコピーし、checkpointとdeckを所定の場所に置き、最後にtar.gzへ固めます。

ここから、Kaggle提出用の `/kaggle/working/submission` と `/kaggle/working/submission.tar.gz` をNotebook内で作成します。

方針:

- `source/` 配下を提出ディレクトリへ丸ごとコピーする
- `checkpoint/policy.pt` を `policy.pt` と `model/policy.pt` の両方に配置する
- `deck/lucario_v61_rank2.csv` を `deck.csv` と `lucario_v61_rank2.csv` の両方に配置する
- archive化前に構造検証を行う

<!-- notebook cell 19 -->

## 10. Kaggle Loader Safety Check

過去に、Kaggle simulation loaderがnamespace内の最後のcallableをagentとして呼んでしまう形のfailureがありました。
そのため、`main.py` 内の最後のtop-level callableが `agent` であることを明示的に確認します。

この確認は、提出packageの実体に対して行います。

<!-- notebook cell 21 -->

## 11. Deck Validation

Deck CSVを読み込み、60枚であることを確認します。
CSV形式は、1行1枚形式または `count` column形式のどちらにも対応します。
また、ローカルpath参照が混入していないことも確認します。

<!-- notebook cell 23 -->

## 12. Source Hygiene Checks

提出packageに、公開Notebookへ入れるべきでないローカルpath、credential、Internet取得処理が混入していないかを簡易検査します。

これは静的な文字列検査です。警告が出た場合は、実際に危険な依存なのか、コメントや説明文による誤検知なのかを確認してください。

<!-- notebook cell 25 -->

## 13. Lightweight Import and Agent Smoke Test

提出ディレクトリ単体で `main.py` をimportし、`agent` がcallableであることを確認します。

ここでは、重いlocal engine評価はデフォルトで実行しません。
competition engine filesがある環境では、`RUN_ENGINE_SMOKE = True` に変更して、別途小規模engine smokeを追加できます。
この公開Notebookでは、package構造・import・deck requestの軽量smokeを標準チェックとします。

<!-- notebook cell 27 -->

## 14. Evaluation Notes

Kaggle public scoreはlive ratingであり、このNotebookから完全再現することはできません。
local panelはdebugには有用ですが、live ladder behaviorと一致しないことがあります。
root agent evaluationよりもpackage-level evaluationの方が提出実態に近いです。
unknown archetypeを単一のclean matchupとして扱うのは危険です。

Cubchoo guard candidateは、2026-07-03 public-meta analysisでUnknown / Dunsparce bucket内のCubchoo-control露出が大きくなったことを受けて追加されました。
最初のpublic score readは不安定で、その後大きく動くことがあります。
このため、このNotebookではpublic scoreを決定論的な指標ではなくrating observationとして扱います。

過去評価値を載せる場合は、Notebookで再計算したものではなくhistorical logであることを明記してください。

<!-- notebook cell 28 -->

## 15. Research Branches Not Used in Submission

以下は研究・診断では使いましたが、この提出agentの推論時には使用していません。

| Branch | Status | Why not used in submitted inference |
|---|---|---|
| Opponent Belief Model | diagnosticsには有用 | 現在の提出packageには不要 |
| Information Set MCTS | prototype / diagnostic | teacher qualityがpromotionに十分安定しなかった |
| Gen1 Candidate | tested | Gen0を安定して上回れなかった |
| MCTS teacher imitation | tested | policy変更局面のoutcome signalが弱かった |
| Top-agent sequence BC | tested | imitationは改善したが harmful drift があった |
| Marnie branch | tested | 現行best lineを上回れなかった |
| Recent Lucario L3/L4 fine-tunes | tested | teacher accuracyは改善したがarena scoreへ転移しなかった |

提出agentは推論時にMCTSを実行しません。
これにより、推論を単純・高速・再現しやすい形に保っています。

<!-- notebook cell 29 -->

## 16. Final Reproducibility Report

最後に、Notebook内で実行した検証結果をまとめます。

<!-- notebook cell 31 -->

## 17. Final Public Note

最後に、このNotebookの立ち位置をまとめます。

このNotebookは、提出pipelineを監査可能かつ再現しやすくすることを目的としています。
主に、提出時の推論architecture、artifact validation、package作成、基本的な安全検証に焦点を当てています。

大規模なpublic episode training、self-play、MCTS研究は、巨大なデータセットと長時間computeを必要とするため、このNotebook内では再実行しません。
public leaderboard scoreはlive rating observationであり、このNotebookから完全に再現されることは期待していません。
