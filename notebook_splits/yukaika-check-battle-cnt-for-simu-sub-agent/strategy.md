# How to Check Battle Count for Kaggle Simulation Submissions

> Extracted from `yukaika__check-battle-cnt-for-simu-sub-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# How to Check Battle Count for Kaggle Simulation Submissions  
# Kaggle Simulationコンペの提出agent対戦回数を確認する方法

This notebook shows how to check **how many episodes / battles a submitted agent has played** in a Kaggle simulation competition.

このNotebookでは、KaggleのSimulation Competitionで、**提出したagentが現在までに何episode / 何対戦したか**を確認します。

![スクリーンショット 2026-07-01 午後2.12.36.png](attachment:295b9d45-3048-413c-a150-2e2d8a8123c4.png)

## Recommended workflow for Kaggle Notebook users  
## Kaggle Notebookで使う場合のおすすめ手順

For most Kaggle Notebook users, the easiest setup is:

Kaggle Notebookで使う場合は、次の流れが一番わかりやすいです。

```text
1. Kaggle Settings → API Tokens (Recommended) → Generate New Token
2. Open this notebook
3. Add-ons → Secrets
4. Add a secret named KAGGLE_API_TOKEN
5. Paste the token into the Value field
6. Enable / attach the secret to this notebook
7. Run this notebook
```

```text
1. Kaggle Settings → API Tokens (Recommended) → 新しいtokenを作成
2. このNotebookを開く
3. Add-ons → Secrets
4. KAGGLE_API_TOKEN という名前でSecretを追加
5. Valueにtokenを貼り付ける
6. このNotebookで使えるようにSecretをONにする
7. Notebookを実行する
```

The notebook reads `KAGGLE_API_TOKEN` from Kaggle Secrets and prepares the Kaggle CLI authentication automatically.

このNotebookは、Kaggle Secretsから `KAGGLE_API_TOKEN` を読み込み、Kaggle CLIで使えるように自動設定します。

It also installs a pinned Kaggle CLI stack first, using `--no-deps` so that Kaggle Notebook's preinstalled packages such as `protobuf`, `pandas`, and `requests` are not unexpectedly replaced.

また、Kaggle CLIを動く組み合わせに固定してインストールします。このとき `--no-deps` を使い、Kaggle Notebookに最初から入っている `protobuf`, `pandas`, `requests` などを不用意に置き換えないようにします。

For the Pokémon TCG AI Battle competition, each episode is a **1 vs 1 battle**, so:

ポケカAIバトルの場合、各episodeは **1 vs 1 の対戦**なので、次のように見ればOKです。

```text
battle count for a submission = number of episodes returned by Kaggle CLI
提出agentの対戦回数 = Kaggle CLIで返ってくるepisode数
```

The key CLI commands are:

使う主なコマンドはこの2つです。

```bash
kaggle competitions submissions pokemon-tcg-ai-battle
kaggle competitions episodes <SUBMISSION_ID> -v > episodes.csv
```

This is useful when your leaderboard score is still unstable and you want to know whether your submitted agent has played enough games yet.

Leaderboardのスコアがまだ不安定なときに、「そもそも何戦くらい消化済みなのか」を確認するために使えます。

## Notes / メモ

- `submissions` shows your past submissions and their submission IDs.  
  `submissions` は自分の提出履歴とsubmission IDを確認するために使います。
- `episodes <SUBMISSION_ID>` lists episodes for one specific simulation competition submission.  
  `episodes <SUBMISSION_ID>` は、その提出agentが参加したepisode一覧を取得します。
- `-v` outputs CSV, which is easy to read with pandas.  
  `-v` を付けるとCSV形式になり、pandasで読みやすくなります。
- The main path in this notebook assumes Kaggle Notebook + Add-ons Secrets.  
  このNotebookのメイン導線は、Kaggle Notebook + Add-ons Secrets を想定しています。
- Local PC / Colab usage is included in the appendix.  
  ローカルPC / Colabでの使い方はAppendixにまとめています。

References / 参考:
- Kaggle CLI simulation competition docs: https://github.com/Kaggle/kaggle-cli/blob/main/docs/simulation_competitions.md
- Kaggle CLI authentication docs: https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md
- Kaggle CLI competition docs: https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md

<!-- notebook cell 2 -->

## 1. Configuration / 設定

Change `COMPETITION` if you want to use this notebook for another simulation competition.

別のSimulationコンペで使う場合は、`COMPETITION` を変更してください。

Set `SUBMISSION_ID` manually if you already know it.  
If `SUBMISSION_ID = None`, the notebook will try to use your latest submission from `kaggle competitions submissions`.

すでにsubmission IDがわかっている場合は、`SUBMISSION_ID` に直接入れてください。  
`SUBMISSION_ID = None` の場合は、`kaggle competitions submissions` の結果から最新提出を自動で選びます。

<!-- notebook cell 4 -->

## 2. Install a Pinned Kaggle CLI Stack Safely  
## 2. Kaggle CLIを安全に固定インストールする

Kaggle Notebook may have an old Kaggle CLI version preinstalled.

Kaggle Notebookには古いKaggle CLIが入っていることがあります。

Two issues can happen:

起きやすい問題は2つあります。

1. Old Kaggle CLI, such as `2.0.2`, may not show the `ref` submission ID column.  
   `2.0.2` など古いKaggle CLIでは、submission IDである `ref` 列が表示されないことがあります。

2. Simply upgrading to the latest packages may install a `kagglesdk` version that fails with:
   単純に最新版へ上げると、次のような `kagglesdk` エラーになることがあります。

```text
ModuleNotFoundError: No module named 'kagglesdk.competitions.legacy'
```

Therefore, this notebook installs a pinned pair:

そのため、このNotebookでは次の組み合わせに固定します。

```text
kaggle==2.2.3
kagglesdk==0.1.31
```

Important: this notebook uses `--no-deps`.

重要: このNotebookでは `--no-deps` を使います。

```bash
pip install --force-reinstall --no-deps kaggle==2.2.3 kagglesdk==0.1.31
```

This avoids replacing Kaggle Notebook's preinstalled packages such as `protobuf`, `pandas`, `requests`, and `jupyter-server`.

これにより、Kaggle Notebookに最初から入っている `protobuf`, `pandas`, `requests`, `jupyter-server` などを巻き込んで更新してしまうのを避けます。

If you previously ran a version of this notebook that produced dependency conflict warnings, restart the notebook session before continuing.

もし以前の版でdependency conflict warningが大量に出た場合は、続行前にNotebook sessionを再起動してください。

<!-- notebook cell 6 -->

## 3. Kaggle Notebook Secrets Setup  
## 3. Kaggle NotebookのSecrets設定

This notebook is designed to use **Kaggle Notebook Add-ons → Secrets** as the main authentication method.

このNotebookでは、**Kaggle Notebookの Add-ons → Secrets** をメインの認証方法として使います。

### What you need to do in the Kaggle UI  
### Kaggle画面でやること

Create an API token from your Kaggle account settings, then add it to this notebook as a secret.

Kaggleアカウント設定でAPI tokenを作成し、このNotebookのSecretとして追加します。

```text
Kaggle Settings
→ API Tokens (Recommended)
→ Generate New Token
→ Copy the token
```

```text
Kaggle Settings
→ API Tokens (Recommended)
→ 新しいtokenを作成
→ tokenをコピー
```

Then, in this notebook:

次に、このNotebook上で:

```text
Add-ons
→ Secrets
→ Add a new secret
→ Label: KAGGLE_API_TOKEN
→ Value: paste your token
→ Enable / attach the secret to this notebook
```

```text
Add-ons
→ Secrets
→ 新しいSecretを追加
→ Label: KAGGLE_API_TOKEN
→ Value: tokenを貼り付ける
→ このNotebookで使えるようにONにする
```

![スクリーンショット 2026-07-01 午後2.10.05.png](attachment:b47c38e7-2e9b-4bb3-a8c2-0cc50c284867.png)

After that, run the next cell. It will read the secret and prepare authentication for Kaggle CLI.

そのあと次のセルを実行します。Secretを読み込み、Kaggle CLIが使える形に自動設定します。

### Important  
### 注意

- Do not paste your token directly into a public notebook cell.  
  tokenを公開Notebookのセルに直接貼らないでください。
- When someone else copies this notebook, they need to add their own `KAGGLE_API_TOKEN` secret.  
  他の人がこのNotebookをコピーして使う場合、その人自身の `KAGGLE_API_TOKEN` Secretを追加する必要があります。
- Local PC / Colab setup is explained in Appendix A.  
  ローカルPC / Colabでの設定はAppendix Aにあります。

<!-- notebook cell 8 -->

## 4. List Your Submissions  
## 4. 自分の提出一覧を見る

This command shows your past submissions for the competition.

このコマンドで、そのコンペに対する自分の提出履歴を見ます。

Important detail:

重要な注意点:

```bash
kaggle competitions submissions <competition>
```

should show a table with a `ref` column. This `ref` is the submission ID.

通常は `ref` 列が表示されます。この `ref` がsubmission IDです。

Example / 例:

```text
ref       fileName           date
54216298  submission.tar.gz  2026-07-01 00:54:24
```

If your output does **not** show `ref`, your Kaggle CLI is probably old.  
Run the upgrade cell above and confirm that the version is at least around `2.2.x`.

もし `ref` が表示されない場合、Kaggle CLIが古い可能性が高いです。  
上の更新セルを実行し、バージョンが少なくとも `2.2.x` 付近になっていることを確認してください。

<!-- notebook cell 10 -->

## 5. Choose a Submission ID  
## 5. submission IDを選ぶ

If `SUBMISSION_ID` was set manually in the first cell, this notebook uses it.

最初のセルで `SUBMISSION_ID` を手入力した場合は、それを使います。

If not, it tries to infer the latest submission ID from the submissions table.

未設定の場合は、提出一覧から最新submission IDを推定します。

### If automatic detection fails  
### 自動検出に失敗する場合

Depending on the Kaggle CLI version or environment, `kaggle competitions submissions -v` may not include an obvious `ref` / `id` column.  
In that case, set `SUBMISSION_ID` manually in the first configuration cell.

Kaggle CLIのバージョンや環境によっては、`kaggle competitions submissions -v` に `ref` / `id` のような列が出ないことがあります。  
その場合は、最初の設定セルで `SUBMISSION_ID` を手入力してください。

Example / 例:

```python
SUBMISSION_ID = 54216298
```

<!-- notebook cell 12 -->

## 6. Download Episode List for the Submission  
## 6. その提出agentのepisode一覧を取得する

This is the core command:

ここがメインです。

```bash
kaggle competitions episodes <SUBMISSION_ID> -v > episodes.csv
```

Because of `> episodes.csv`, the result is saved to a file instead of being printed to the screen.

`> episodes.csv` を付けると、画面には表示されず、`episodes.csv` に保存されます。


### Note about helper/footer rows  
### 案内文の行について

Some Kaggle CLI versions append helper text after the episode CSV, such as:

Kaggle CLIのバージョンによっては、episode CSVのあとに次のような案内文が付くことがあります。

```text
Use "kaggle competitions replay <episode_id>" ...
or "kaggle competitions logs <episode_id> <agent_id>" ...
```

This is not an episode row.  
The helper function above removes these lines before reading the CSV with pandas.

これはepisodeの行ではありません。  
上の読み込み関数では、pandasで読む前にこのような行を除外しています。

<!-- notebook cell 14 -->

## 7. Count Battles  
## 7. 対戦回数を数える

For Pokémon TCG AI Battle, episodes are 1 vs 1 battles.

ポケカAIバトルでは、episodeは1 vs 1の対戦です。

Therefore:

したがって、次のように見ればOKです。

```text
battle_count = number of episode rows
対戦回数 = episode行数
```

If the CSV contains a `state` or `status` column, you can also check how many episodes are completed / running / failed.

CSVに `state` や `status` 列があれば、完了済み・実行中・失敗などの内訳も確認できます。

<!-- notebook cell 16 -->

## 8. Quick Local PC Usage  
## 8. ローカルPCで素早く確認する方法

If you already have Kaggle CLI working on your local PC, the fastest workflow is:

すでにローカルPCでKaggle CLIが動く状態なら、最短手順は次です。

### Step 1. List your submissions  
### Step 1. 提出一覧を見る

Run:

次を実行します。

```bash
kaggle competitions submissions pokemon-tcg-ai-battle
```

Look at the `ref` column.  
That `ref` value is the submission ID.

`ref` 列を見ます。  
この `ref` がsubmission IDです。

Example:

例:

```text
ref       fileName           date
54216298  submission.tar.gz  2026-07-01 00:54:24
```

### Step 2. Download episodes for one submission  
### Step 2. その提出のepisode一覧を保存する

Replace `54216298` with your own submission ID.

`54216298` は自分のsubmission IDに置き換えてください。

```bash
kaggle competitions episodes 54216298 -v > episodes.csv
```

The `>` redirects the output to `episodes.csv`, so nothing is printed on the terminal if it succeeds.

`>` は出力を `episodes.csv` に保存するという意味なので、成功してもターミナルには何も表示されません。

### Step 3. Count battles with Python  
### Step 3. Pythonで対戦回数を数える

Run this in your terminal:

ターミナルで次を実行します。

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("episodes.csv")
print(df.head())
print()
print("battle count:", len(df))
print("columns:", df.columns.tolist())

if "state" in df.columns:
    print()
    print(df["state"].value_counts(dropna=False))
PY
```

For Pokémon TCG AI Battle, each episode is a 1 vs 1 battle, so:

ポケカAIバトルでは、各episodeが1 vs 1の対戦なので、次のように見ればOKです。

```text
battle count = number of rows in episodes.csv
対戦回数 = episodes.csv の行数
```

### Optional: remove Kaggle CLI helper/footer rows  
### 任意: Kaggle CLIの案内文行を除外する

Some Kaggle CLI versions append helper text such as:

Kaggle CLIのバージョンによっては、次のような案内文が混ざることがあります。

```text
Use "kaggle competitions replay <episode_id>" ...
or "kaggle competitions logs <episode_id> <agent_id>" ...
```

If that happens, use this slightly safer version:

その場合は、次の少し安全な版を使ってください。

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("episodes.csv")

helper_pattern = r'kaggle competitions replay|kaggle competitions logs|^Use |^or "kaggle competitions logs'
helper_mask = df.astype(str).apply(
    lambda col: col.str.contains(helper_pattern, regex=True, na=False)
).any(axis=1)
df = df.loc[~helper_mask].reset_index(drop=True)

if "id" in df.columns:
    df = df[df["id"].astype(str).str.fullmatch(r"\d+")].reset_index(drop=True)

print(df.head())
print()
print("battle count:", len(df))
print("columns:", df.columns.tolist())

if "state" in df.columns:
    print()
    print(df["state"].value_counts(dropna=False))
PY
```

<!-- notebook cell 17 -->

## 9. Optional: Save a Small Summary CSV  
## 9. 任意: 集計結果をCSVに保存する

This is useful if you want to track battle counts over time.

時間をおいて何度か確認し、対戦回数の増え方を記録したい場合に便利です。

<!-- notebook cell 19 -->

# Appendix A. Authentication Details for First-Time Users  
# Appendix A. 初めて使う人向け: 認証設定の詳細

The main notebook path uses Kaggle Notebook Secrets:

このNotebookのメイン導線では、Kaggle NotebookのSecretsを使います。

```text
Kaggle Settings → API Tokens (Recommended) → Generate New Token
Add-ons → Secrets → KAGGLE_API_TOKEN
```

```text
Kaggle Settings → API Tokens (Recommended) → 新しいtokenを作成
Add-ons → Secrets → KAGGLE_API_TOKEN
```

This appendix gives more details and also explains local PC / Colab setup.

このAppendixでは、その詳細と、ローカルPC / Colabでの設定も説明します。

## A.1 Kaggle Notebook: Add-ons → Secrets  
## A.1 Kaggle Notebook: Add-ons → Secrets を使う

In Kaggle Notebook, add the token as a secret.

Kaggle Notebookでは、tokenをSecretとして追加します。

```text
Add-ons
→ Secrets
→ Add a new secret
→ Label: KAGGLE_API_TOKEN
→ Value: your API token
→ Enable / attach the secret to this notebook
```

```text
Add-ons
→ Secrets
→ 新しいSecretを追加
→ Label: KAGGLE_API_TOKEN
→ Value: 自分のAPI token
→ このNotebookで使えるようにON
```

Then this notebook reads it with:

このNotebookでは、次のように読み込みます。

```python
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
token = secrets.get_secret("KAGGLE_API_TOKEN")
```

The notebook then writes the token to:

その後、Kaggle CLIで安定して使えるように、次の場所にも書き込みます。

```text
~/.kaggle/access_token
```

## A.2 Local PC / Colab: environment variable  
## A.2 ローカルPC / Colab: 環境変数に入れる場合

You can set the token as an environment variable.

tokenを環境変数として設定する方法です。

```bash
export KAGGLE_API_TOKEN="paste-your-token-here"
```

Pythonから設定する場合は次のようにできます。

```python
import os
os.environ["KAGGLE_API_TOKEN"] = "paste-your-token-here"
```

However, do not put the raw token in a public notebook.

ただし、公開Notebookに生tokenを直接書かないでください。

## A.3 Local PC / Colab: access_token file  
## A.3 ローカルPC / Colab: access_tokenファイルに保存する場合

The Kaggle CLI can also read the token from:

Kaggle CLIは次のファイルからtokenを読むこともできます。

```text
~/.kaggle/access_token
```

Example:

例:

```bash
mkdir -p ~/.kaggle
echo "paste-your-token-here" > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token
```

On Windows, the location may differ depending on your shell and environment.

Windowsでは、使っているshellや環境によって保存場所が変わることがあります。

## A.4 Legacy method: kaggle.json  
## A.4 旧方式: kaggle.json

Many older tutorials use `kaggle.json`.

古い記事では `kaggle.json` を使う方法がよく紹介されています。

Typical steps:

一般的な流れ:

```text
Kaggle account settings
→ Create Legacy API Key
→ Download kaggle.json
→ Put it in ~/.kaggle/kaggle.json
```

```bash
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

This still works in many environments, but the newer API token method is preferred when available.

この方式も多くの環境で動きますが、新しいAPI token方式が使える場合はそちらを優先するのがよさそうです。

## A.5 Quick authentication test  
## A.5 認証できているか確認する

Run:

次を実行します。

```bash
kaggle competitions list -s pokemon
```

If it returns competition results without an authentication error, the setup is probably OK.

認証エラーが出ずにcompetition一覧が返ってくれば、だいたい設定できています。

<!-- notebook cell 20 -->

# Appendix B. Troubleshooting  
# Appendix B. よくあるトラブル

## B.1 The command prints nothing  
## B.1 コマンドを実行しても何も表示されない

If you use:

次のように実行した場合:

```bash
kaggle competitions episodes <SUBMISSION_ID> -v > episodes.csv
```

nothing appears on the screen because `>` redirects the output to `episodes.csv`.

`>` によって出力が `episodes.csv` に保存されるため、画面には何も表示されません。

Check it with:

次で確認できます。

```bash
ls -lh episodes.csv
head episodes.csv
wc -l episodes.csv
```

## B.2 `episodes.csv` is empty  
## B.2 `episodes.csv` が空

Possible causes:

考えられる原因:

- the submission has no episodes yet  
  その提出agentがまだ対戦していない
- the submission ID is wrong  
  submission IDが違う
- the submission is not yours / you do not have permission  
  自分の提出ではない、または権限がない
- Kaggle CLI authentication failed  
  Kaggle CLIの認証に失敗している

## B.3 `ModuleNotFoundError` from `kagglesdk`  
## B.3 `kagglesdk` の `ModuleNotFoundError`

This can happen if the local Python / Kaggle CLI environment is broken.

ローカルPython環境やKaggle CLIの依存関係が壊れている場合に起きることがあります。

A simple fix is to use a clean Python 3.11 or 3.12 virtual environment:

Python 3.11 または 3.12 で新しいvenvを作ると直ることがあります。

```bash
python3.12 -m venv .venv-kaggle
source .venv-kaggle/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -U kaggle
kaggle --version
```

## B.4 The latest submission was not selected correctly  
## B.4 最新提出が正しく選ばれていない

If automatic selection looks wrong, set `SUBMISSION_ID` manually in the first configuration cell.

自動選択が怪しい場合は、最初の設定セルで `SUBMISSION_ID` を手入力してください。

```python
SUBMISSION_ID = 54216298
```


## B.5 `ref` column does not appear in submissions  
## B.5 submissionsに `ref` 列が出ない

If:

次のコマンドで:

```bash
kaggle competitions submissions pokemon-tcg-ai-battle
```

you only see:

次のように `fileName` から始まり、`ref` が無い場合:

```text
fileName          date                        status
submission.tar.gz 2026-07-01 00:54:24.093000 SubmissionStatus.COMPLETE
```

your Kaggle CLI is probably old.  
For example, Kaggle CLI `2.0.2` may not show the `ref` column in some environments.

Kaggle CLIが古い可能性が高いです。  
たとえば `2.0.2` では、環境によって `ref` 列が表示されないことがあります。

Run:

次を実行してください。

```bash
pip install --no-cache-dir --force-reinstall --no-deps kaggle==2.2.3 kagglesdk==0.1.31
kaggle --version
```

In a Kaggle Notebook, use the pinned install cell near the top of this notebook.  
If the version still shows `2.0.2` or import fails, restart the notebook session and run again.

Kaggle Notebookでは、このNotebook上部の固定インストールセルを使ってください。  
それでも `2.0.2` のまま、またはimportに失敗する場合は、Notebook sessionを再起動してから再実行してください。


## B.6 `kagglesdk.competitions.legacy` import error  
## B.6 `kagglesdk.competitions.legacy` のimportエラー

If you see:

次のエラーが出る場合:

```text
ModuleNotFoundError: No module named 'kagglesdk.competitions.legacy'
```

do not simply install the newest packages.  
Use the pinned pair from this notebook:

単純に最新版へ上げるのではなく、このNotebookの固定バージョンを使ってください。

```bash
pip install --no-cache-dir --force-reinstall --no-deps kaggle==2.2.3 kagglesdk==0.1.31
```

If it still fails, restart the notebook session and run all cells again.

それでも失敗する場合は、Notebook sessionを再起動して、最初から再実行してください。


## B.7 Dependency conflict warnings after pip install  
## B.7 pip install後にdependency conflict warningが出る

If you see warnings like:

次のようなwarningが大量に出た場合:

```text
protobuf ... incompatible
pandas ... incompatible
requests ... incompatible
jupyter-server ... incompatible
```

it means pip tried to update dependencies used by the notebook environment.

これは、pipがNotebook環境で使われている依存パッケージまで更新しようとした、という意味です。

Use the `--no-deps` install command instead:

次のように `--no-deps` を付けてインストールしてください。

```bash
pip install --no-cache-dir --force-reinstall --no-deps kaggle==2.2.3 kagglesdk==0.1.31
```

If you already ran an install command that changed packages such as `protobuf`, `pandas`, or `requests`, the safest fix is to restart the notebook session and run this notebook again from the top.

すでに `protobuf`, `pandas`, `requests` などが更新されてしまった場合は、Notebook sessionを再起動して、このNotebookを最初から実行するのが一番安全です。


## B.8 A row starts with `Use "kaggle competitions replay ..."`  
## B.8 `Use "kaggle competitions replay ..."` という行が入る

If the episode table contains a row like:

episode一覧に次のような行が混ざる場合があります。

```text
Use "kaggle competitions replay <episode_id>" ...
or "kaggle competitions logs <episode_id> <agent_id>" ...
```

This is a helper message printed by Kaggle CLI, not an actual episode.  
It should be ignored when counting battles.

これはKaggle CLIが出している案内文で、実際のepisodeではありません。  
対戦回数を数えるときは除外してください。

This notebook filters those helper rows before reading the CSV with pandas.

このNotebookでは、pandasで読む前にこの案内文の行を除外しています。


If the helper row still appears, make sure you re-ran the cell that defines `kaggle_csv()` and `drop_kaggle_cli_helper_rows()` before re-running the episode download cell.

それでも案内文の行が残る場合は、`kaggle_csv()` と `drop_kaggle_cli_helper_rows()` を定義しているセルを再実行してから、episode取得セルを再実行してください。

As an extra guard, this notebook keeps only rows where `id` is numeric.

追加の安全策として、このNotebookでは `id` が数値の行だけをepisodeとして残します。
