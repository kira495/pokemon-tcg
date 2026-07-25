# Extracted from teisnestech__notebook492e915666.ipynb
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
import os
import tarfile

files_to_pack = ["main.py", "legal_check.py", "g13_oracle.json", "deck.csv"]

print("Sjekker at filene er på plass...")
for f in files_to_pack:
    if not os.path.exists(f):
        print(f"❌ Mangler: {f} (Sørg for at den ligger i rotkatalogen her)")
    else:
        print(f"✅ Fant: {f}")

# Pakker alt helt flatt
try:
    with tarfile.open("submission.tar.gz", "w:gz") as tar:
        for f in files_to_pack:
            if os.path.exists(f):
                tar.add(f, arcname=f) 
    print("\n🚀 Suksess! 'submission.tar.gz' er generert og klar for nedlasting.")
except Exception as e:
    print(f"\nNoe gikk galt under pakking: {e}")

# %% [notebook cell 3]
