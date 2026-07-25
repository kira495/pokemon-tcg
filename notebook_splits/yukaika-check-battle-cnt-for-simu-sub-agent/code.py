# Extracted from yukaika__check-battle-cnt-for-simu-sub-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
COMPETITION = "pokemon-tcg-ai-battle"

# Example / 例:
# SUBMISSION_ID = 54216298
SUBMISSION_ID = None

EPISODES_CSV = "episodes.csv"
SUBMISSIONS_CSV = "submissions.csv"

# %% [notebook cell 5]
import os
import sys
import shutil
import subprocess
from pathlib import Path

# Make sure user-level console scripts are visible.
# Kaggle Notebookでは pip install --user の実行ファイルが ~/.local/bin に入ることがあるため、PATHに追加します。
USER_BIN = str(Path.home() / ".local" / "bin")
if USER_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = USER_BIN + os.pathsep + os.environ.get("PATH", "")

def run_cmd(cmd, check=True):
    print("$", " ".join(map(str, cmd)))
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
    )

def run_and_print(cmd, check=False, max_chars=4000):
    result = run_cmd(cmd, check=check)
    print(result.stdout[:max_chars])
    if len(result.stdout) > max_chars:
        print("... output truncated ...")
    return result

print("Current kaggle executable:")
print("kaggle path:", shutil.which("kaggle"))

print("\nCurrently installed package metadata:")
run_and_print([sys.executable, "-m", "pip", "show", "kaggle", "kagglesdk"], check=False)

# Do NOT call `kaggle --version` before fixing packages, because a broken install may throw a long traceback.
# パッケージが壊れている場合、`kaggle --version` は長いTracebackを出すため、修復前には呼びません。

print("\nInstalling pinned Kaggle CLI stack without dependencies...")
subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "--no-cache-dir",
    "--force-reinstall",
    "--no-deps",
    "kaggle==2.2.3",
    "kagglesdk==0.1.31",
])

# Re-check metadata.
# インストール後のメタデータを確認します。
print("\nAfter pinned install:")
run_and_print([sys.executable, "-m", "pip", "show", "kaggle", "kagglesdk"], check=False)

# Import test.
# importできるか確認します。
print("\nImport test:")
test = subprocess.run(
    [
        sys.executable,
        "-c",
        "import kaggle, kagglesdk; print('kaggle import OK'); print('kagglesdk import OK')",
    ],
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    env=os.environ.copy(),
)
print(test.stdout)

if test.returncode != 0:
    raise RuntimeError(
        "Kaggle import still failed. Restart the Kaggle Notebook session and run all cells again."
    )

# Now it is safe to call the CLI.
# ここまで通ればCLIを呼んでOKです。
print("\nKaggle CLI version:")
version = run_cmd(["kaggle", "--version"], check=False)
print(version.stdout)

if version.returncode != 0:
    raise RuntimeError(
        "Kaggle CLI command still failed. Restart the notebook session and run all cells again."
    )

# %% [notebook cell 7]
import os
from pathlib import Path

def read_kaggle_secret(name):
    # Works inside Kaggle Notebook when:
    # 1. Add-ons → Secrets has the secret
    # 2. The secret is enabled / attached to this notebook
    #
    # Kaggle Notebook内で、次の条件を満たす場合に読み込めます。
    # 1. Add-ons → Secrets にSecretがある
    # 2. そのSecretがこのNotebookでONになっている
    try:
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
        return secrets.get_secret(name)
    except Exception as e:
        print(f"Could not read Kaggle Secret: {name}")
        print("If you are on Kaggle Notebook, check Add-ons → Secrets.")
        print("Reason:", type(e).__name__, str(e)[:200])
        return None

# Main recommended path:
# Kaggle Notebook Add-ons → Secrets → KAGGLE_API_TOKEN
#
# メイン推奨ルート:
# Kaggle Notebook Add-ons → Secrets → KAGGLE_API_TOKEN
token = os.environ.get("KAGGLE_API_TOKEN") or read_kaggle_secret("KAGGLE_API_TOKEN")

if token:
    os.environ["KAGGLE_API_TOKEN"] = token

    # Some Kaggle CLI versions/environments read ~/.kaggle/access_token.
    # To make the CLI work consistently, write the token there too.
    #
    # Kaggle CLIのバージョン/環境によっては ~/.kaggle/access_token を読むため、
    # 安定して動くようにファイルにも書き込みます。
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    token_path = kaggle_dir / "access_token"
    token_path.write_text(token)
    token_path.chmod(0o600)

    print("KAGGLE_API_TOKEN loaded from Secrets/environment.")
    print("Created/updated:", token_path)
else:
    print("KAGGLE_API_TOKEN is not set.")
    print("On Kaggle Notebook, add it via: Add-ons → Secrets → KAGGLE_API_TOKEN")
    print("Local PC / Colab users can see Appendix A.")

# Legacy fallback:
# If you use old-style KAGGLE_USERNAME / KAGGLE_KEY secrets, this notebook can still read them.
#
# 旧方式の予備:
# KAGGLE_USERNAME / KAGGLE_KEY をSecretsに入れている場合も、一応読み込めます。
for name in ["KAGGLE_USERNAME", "KAGGLE_KEY"]:
    if not os.environ.get(name):
        value = read_kaggle_secret(name)
        if value:
            os.environ[name] = value

print()
print("Authentication status check:")
print("KAGGLE_API_TOKEN set:", bool(os.environ.get("KAGGLE_API_TOKEN")))
print("KAGGLE_USERNAME set:", bool(os.environ.get("KAGGLE_USERNAME")))
print("KAGGLE_KEY set:", bool(os.environ.get("KAGGLE_KEY")))
print("~/.kaggle/access_token exists:", (Path.home() / ".kaggle" / "access_token").exists())
print("~/.kaggle/kaggle.json exists:", (Path.home() / ".kaggle" / "kaggle.json").exists())

# %% [notebook cell 9]
import re
import pandas as pd
from io import StringIO

def parse_submissions_table(raw_text):
    """
    Parse `kaggle competitions submissions <competition>` table output.

    Newer Kaggle CLI versions should include:
        ref  fileName  date  description  status  publicScore  privateScore

    古いKaggle CLIではref列が出ないことがあります。
    """
    rows = []
    for line in raw_text.splitlines():
        line = line.rstrip()
        if not line:
            continue

        # Submission rows should start with a long integer ref in newer CLI.
        # 新しいCLIでは、提出行が長い整数のrefから始まります。
        m = re.match(
            r"^\s*(\d{6,12})\s+(.+?)\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s+(.*?)\s+(SubmissionStatus\.\w+)\s+([\d\.\-NaN]*)\s*([\d\.\-NaN]*)?\s*$",
            line,
        )
        if m:
            rows.append({
                "ref": m.group(1),
                "fileName": m.group(2).strip(),
                "date": m.group(3).strip(),
                "description": m.group(4).strip(),
                "status": m.group(5).strip(),
                "publicScore": m.group(6).strip() if m.group(6) else None,
                "privateScore": m.group(7).strip() if m.group(7) else None,
            })

    return pd.DataFrame(rows)

# Use non-verbose output because it should keep the `ref` column in newer CLI versions.
# ref列を拾うため、ここでは -v を付けない通常表示を使います。
sub_result = run_cmd(["kaggle", "competitions", "submissions", COMPETITION], check=True)
submissions_raw = sub_result.stdout

print(submissions_raw[:4000])

subs = parse_submissions_table(submissions_raw)

if subs.empty:
    print("\nCould not parse any submission refs from the output above.")
    print("Most likely cause: Kaggle CLI is too old and does not show the `ref` column.")
    print("Please check the CLI version cell above. If it still says 2.0.2, restart the notebook session after upgrade.")
    print("You can also set SUBMISSION_ID manually in the first configuration cell if you already know it.")
    print("Example: SUBMISSION_ID = 54216298")
else:
    print("parsed submissions:", len(subs))
    print("columns:", subs.columns.tolist())
    display(subs.head(20))
# save command (comment out for exhibition)
# subs.to_csv(SUBMISSIONS_CSV, index=False)
# print("saved:", SUBMISSIONS_CSV)

# %% [notebook cell 11]
def pick_submission_id(subs, manual_id=None):
    if manual_id is not None:
        return str(manual_id)

    if len(subs) == 0:
        raise ValueError(
            "Could not find submission IDs because the submissions table has no parsed `ref` values. "
            "Most likely your Kaggle CLI is still too old and does not show the `ref` column. "
            "Run the upgrade cell, restart the notebook session if needed, or set SUBMISSION_ID manually. "
            "Example: SUBMISSION_ID = 54216298"
        )

    if "ref" in subs.columns and pd.notna(subs.iloc[0]["ref"]):
        return str(subs.iloc[0]["ref"])

    raise ValueError(
        "Could not infer submission ID automatically. "
        "Please set SUBMISSION_ID manually in the configuration cell. "
        "For example: SUBMISSION_ID = 54216298"
    )

submission_id = pick_submission_id(subs, SUBMISSION_ID)
print("Using submission_id:", submission_id)

# %% [notebook cell 13]
import subprocess
from io import StringIO
import pandas as pd

episodes_cmd = ["kaggle", "competitions", "episodes", str(submission_id), "-v"]

def run_kaggle_episodes_csv(command):
    """
    Run `kaggle competitions episodes <submission_id> -v`
    and return a pandas DataFrame.

    This cell is self-contained and does not require kaggle_csv().
    このセルだけで動くようにしており、kaggle_csv() は不要です。
    """
    print("$", " ".join(command))

    result = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    raw = result.stdout.strip()
    if not raw:
        raise RuntimeError("Kaggle CLI returned empty output.")

    lines = raw.splitlines()

    # Find the CSV header. For episodes it is usually:
    # id,createTime,endTime,state,type
    #
    # CSVヘッダーを探します。episodesの場合は通常:
    # id,createTime,endTime,state,type
    header_idx = None
    for i, line in enumerate(lines):
        lower = line.lower()
        if "," in line and "id" in lower and "state" in lower:
            header_idx = i
            break

    if header_idx is None:
        print(raw[:4000])
        raise RuntimeError("Could not find the episode CSV header in Kaggle CLI output.")

    # Keep only lines that look like the same CSV shape as the header.
    # Kaggle CLI sometimes appends helper text after the CSV body.
    #
    # ヘッダーと同じ列数のCSV行だけ残します。
    # Kaggle CLIはCSV本体のあとに案内文を付けることがあります。
    header = lines[header_idx]
    expected_commas = header.count(",")

    csv_lines = []
    for line in lines[header_idx:]:
        stripped = line.strip()
        if not stripped:
            continue
        if "kaggle competitions replay" in stripped:
            continue
        if "kaggle competitions logs" in stripped:
            continue
        if stripped.startswith("Use "):
            continue
        if stripped.startswith("or "):
            continue
        if line.count(",") == expected_commas:
            csv_lines.append(line)

    csv_text = "\n".join(csv_lines)
    return pd.read_csv(StringIO(csv_text))

def clean_episode_rows(df):
    """
    Keep only real episode rows.

    Robust rule:
    - id is numeric
    - createTime/endTime/state/type are present
    - state starts with EpisodeState.
    - type starts with EpisodeType.

    本物のepisode行だけ残します。
    CLIの案内文やNaN混入行を除外します。
    """
    before = len(df)
    df = df.copy()

    helper_pattern = r'kaggle competitions replay|kaggle competitions logs|^Use |^or "kaggle competitions logs'
    helper_mask = df.astype(str).apply(
        lambda col: col.str.contains(helper_pattern, regex=True, na=False)
    ).any(axis=1)
    df = df.loc[~helper_mask].reset_index(drop=True)

    required_cols = ["id", "createTime", "endTime", "state", "type"]

    if all(c in df.columns for c in required_cols):
        df = df.dropna(subset=required_cols).reset_index(drop=True)
        df = df[
            df["id"].astype(str).str.fullmatch(r"\d+")
            & df["createTime"].astype(str).str.match(r"\d{4}-\d{2}-\d{2}", na=False)
            & df["endTime"].astype(str).str.match(r"\d{4}-\d{2}-\d{2}", na=False)
            & df["state"].astype(str).str.startswith("EpisodeState.", na=False)
            & df["type"].astype(str).str.startswith("EpisodeType.", na=False)
        ].reset_index(drop=True)
    elif "id" in df.columns:
        df = df[df["id"].astype(str).str.fullmatch(r"\d+")].reset_index(drop=True)

    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)

    dropped = before - len(df)
    if dropped:
        print(f"Dropped malformed/helper/NaN rows: {dropped}")

    return df

# Download, clean, and save episodes.
# episode一覧を取得、掃除、保存します。
eps = run_kaggle_episodes_csv(episodes_cmd)
eps = clean_episode_rows(eps)

# save command (comment out for exhibition)
# eps.to_csv(EPISODES_CSV, index=False)

print("episodes:", len(eps))
print("columns:", eps.columns.tolist())
print("saved:", EPISODES_CSV)

display(eps.head(20))
display(eps.tail(5))

# %% [notebook cell 15]
# Final safety cleaning before counting.
# 数える直前にも最終チェックします。
if "clean_episode_rows" in globals():
    eps = clean_episode_rows(eps)

battle_count = len(eps)

print("=" * 60)
print("Submission ID:", submission_id)
print("Battle count:", battle_count)
print("=" * 60)

if "state" in eps.columns:
    print()
    print("state counts:")
    display(eps["state"].value_counts(dropna=False).rename_axis("state").reset_index(name="count"))

if "type" in eps.columns:
    print()
    print("type counts:")
    display(eps["type"].value_counts(dropna=False).rename_axis("type").reset_index(name="count"))

display(eps.tail(10))

# %% [notebook cell 18]
# from datetime import datetime, timezone

# summary = pd.DataFrame([{
#     "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
#     "competition": COMPETITION,
#     "submission_id": submission_id,
#     "battle_count": battle_count,
# }])

# summary_path = f"battle_count_summary_{submission_id}.csv"
# summary.to_csv(summary_path, index=False)

# display(summary)
# print("saved:", summary_path)
