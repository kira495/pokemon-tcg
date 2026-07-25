# Extracted from maimai392618__hennsyuutyuu.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [notebook cell 2]
import shutil
import os

sample_dir = "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission"

shutil.copy(f"{sample_dir}/main.py", "/kaggle/working/main.py")
shutil.copy(f"{sample_dir}/deck.csv", "/kaggle/working/deck.csv")

print("copied main.py and deck.csv")
print(os.listdir("/kaggle/working"))

# %% [notebook cell 3]
print("=== main.py ===")
with open("/kaggle/working/main.py", "r") as f:
    print(f.read()[:1000])

print("=== deck.csv ===")
with open("/kaggle/working/deck.csv", "r") as f:
    for i in range(10):
        print(f.readline().strip())

# %% [notebook cell 4]
import tarfile

submission_path = "/kaggle/working/submission.tar.gz"

with tarfile.open(submission_path, "w:gz") as tar:
    tar.add("/kaggle/working/main.py", arcname="main.py")
    tar.add("/kaggle/working/deck.csv", arcname="deck.csv")

print("created:", submission_path)

# %% [notebook cell 5]
import tarfile

with tarfile.open("/kaggle/working/submission.tar.gz", "r:gz") as tar:
    for member in tar.getmembers():
        print(member.name)

# %% [notebook cell 6]
import shutil
import os
import tarfile

sample_dir = "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission"
working_dir = "/kaggle/working"

# 古い提出用ファイルを削除
for path in [
    f"{working_dir}/main.py",
    f"{working_dir}/deck.csv",
    f"{working_dir}/submission.tar.gz"
]:
    if os.path.exists(path):
        os.remove(path)

# 古いcgフォルダを削除
if os.path.exists(f"{working_dir}/cg"):
    shutil.rmtree(f"{working_dir}/cg")

# サンプル提出物をコピー
shutil.copy(f"{sample_dir}/main.py", f"{working_dir}/main.py")
shutil.copy(f"{sample_dir}/deck.csv", f"{working_dir}/deck.csv")
shutil.copytree(f"{sample_dir}/cg", f"{working_dir}/cg")

# cgフォルダ込みで submission.tar.gz を作成
submission_path = f"{working_dir}/submission.tar.gz"

with tarfile.open(submission_path, "w:gz") as tar:
    tar.add(f"{working_dir}/main.py", arcname="main.py")
    tar.add(f"{working_dir}/deck.csv", arcname="deck.csv")
    tar.add(f"{working_dir}/cg", arcname="cg")

print("submission.tar.gz created")

# 中身を確認
with tarfile.open(submission_path, "r:gz") as tar:
    for member in tar.getmembers():
        print(member.name)

# %% [notebook cell 7]
# 草イワパレス環境用デッキ
ishizumai_id = 344
iwaparesu_id = 345

deck = [ishizumai_id] * 30 + [iwaparesu_id] * 30

with open("/kaggle/working/deck.csv", "w") as f:
    for card_id in deck:
        f.write(str(card_id) + "\n")

print("deck.csv created")
print("deck size:", len(deck))
print("イシズマイ:", deck.count(ishizumai_id))
print("イワパレス:", deck.count(iwaparesu_id))

# %% [notebook cell 8]
import tarfile
import os

submission_path = "/kaggle/working/submission.tar.gz"

with tarfile.open(submission_path, "w:gz") as tar:
    tar.add("/kaggle/working/main.py", arcname="main.py")
    tar.add("/kaggle/working/deck.csv", arcname="deck.csv")
    
    if os.path.exists("/kaggle/working/cg"):
        tar.add("/kaggle/working/cg", arcname="cg")

print("created:", submission_path)

with tarfile.open(submission_path, "r:gz") as tar:
    for member in tar.getmembers():
        print(member.name)
