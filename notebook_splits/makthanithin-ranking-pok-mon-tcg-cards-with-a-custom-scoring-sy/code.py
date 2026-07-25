# Extracted from makthanithin__ranking-pok-mon-tcg-cards-with-a-custom-scoring-sy.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]


# %% [notebook cell 3]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", None)

# %% [notebook cell 4]
import os

for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        if "EN_Card_Data.csv" in filename:
            print(os.path.join(dirname, filename))

# %% [notebook cell 5]
import pandas as pd

df = pd.read_csv(
    "/kaggle/input/competitions/pokemon-tcg-ai-battle/EN_Card_Data.csv"
)

print("Shape:", df.shape)

df.head()

# %% [notebook cell 6]
print("Total Cards:", len(df))

print("\nColumns:")
for col in df.columns:
    print(col)

# %% [notebook cell 7]
df.info()

# %% [notebook cell 8]
df.isnull().sum().sort_values(ascending=False).head(20)

# %% [notebook cell 9]
df["HP"] = pd.to_numeric(df["HP"], errors="coerce")
df["Damage"] = pd.to_numeric(df["Damage"], errors="coerce")
df["Retreat"] = pd.to_numeric(df["Retreat"], errors="coerce")

df[["HP","Damage","Retreat"]].head()

# %% [notebook cell 10]
print(df[['HP','Damage','Retreat']].info())
print(df[['HP','Damage','Retreat']].head(10))

# %% [notebook cell 11]
df['HP'] = pd.to_numeric(df['HP'], errors='coerce')
df['Damage'] = pd.to_numeric(df['Damage'], errors='coerce')
df['Retreat'] = pd.to_numeric(df['Retreat'], errors='coerce')

df['Nithin_Score'] = (
    df['HP'].fillna(0) * 0.4 +
    df['Damage'].fillna(0) * 0.5 -
    df['Retreat'].fillna(0) * 15
)

df[['Card Name','Nithin_Score']].sort_values(
    by='Nithin_Score',
    ascending=False
).head(20)

# %% [notebook cell 12]


# %% [notebook cell 14]
top20 = df[['Card Name','HP','Damage','Retreat','Nithin_Score']] \
            .sort_values('Nithin_Score', ascending=False) \
            .head(20)

top20

# %% [notebook cell 15]
import matplotlib.pyplot as plt

top10 = top20.head(10)

plt.figure(figsize=(10,5))
plt.barh(top10['Card Name'], top10['Nithin_Score'])
plt.xlabel("Nithin Score")
plt.title("Top 10 Pokémon Cards")
plt.show()

# %% [notebook cell 17]
df[['HP','Damage','Retreat']].describe()

# %% [notebook cell 19]
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.scatter(df['HP'], df['Damage'])
plt.xlabel("HP")
plt.ylabel("Damage")
plt.title("HP vs Damage")
plt.show()
