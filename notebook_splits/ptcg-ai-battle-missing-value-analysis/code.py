# Extracted from ptcg-ai-battle-missing-value-analysis.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt
import seaborn as sns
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
df = pd.read_csv ("/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv")
df_jp = pd.read_csv("/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/JP_Card_Data.csv")

# %% [notebook cell 3]
df_jp.head()

# %% [notebook cell 4]
df.head()

# %% [notebook cell 6]
def profile_columnar_missingness(df):
    total_rows = len(df)
    missing_counts = df.isna().sum()
    
    profile = pd.DataFrame({
        'column': df.columns,
        'missing_count': missing_counts.values,
        'non_missing_count': total_rows - missing_counts.values,
        'missing_rate': (missing_counts.values / total_rows) * 100  # as percentage
    })
    
    return profile

# %% [notebook cell 7]
profile_columnar_missingness(df)

# %% [notebook cell 8]
profile_columnar_missingness(df_jp)

# %% [notebook cell 9]
def compare_columns_missingness (df , other_df):
    df_profile = profile_columnar_missingness(df)
    other_df_profile = profile_columnar_missingness(other_df)
    comparison_df = pd.DataFrame ({
        "column_en": df_profile['column'],
        "column_jp" : other_df_profile['column'],
        "column_en_missing_rate": df_profile['missing_rate'],
        "column_jp_missing_rate": other_df_profile["missing_rate"],
        "missing_rate_diff": df_profile["missing_rate"] - other_df_profile["missing_rate"]
    
    })
    return comparison_df

# %% [notebook cell 10]
compare_columns_missingness (df ,  df_jp)

# %% [notebook cell 12]
def profile_columnar_distribution (df) :
    cols_missing_rates = df.isna().mean(axis=0)*100
    dist =pd.DataFrame({
    "mean_missing_rate" :float(cols_missing_rates.mean()),
    "median_missing_rate" :float(cols_missing_rates.median()),
    "std_missing_rate" :float(cols_missing_rates.std()),
    "min_missing_rate": float(cols_missing_rates.min()),
    "max_missing_rate":float(cols_missing_rates.max()),
    "p90_missing_rate":float(cols_missing_rates.quantile(0.90)),
    "p95_missing_rate":float(cols_missing_rates.quantile(0.95)),
    "p99_missing_rate":float(cols_missing_rates.quantile(0.99)),
        
    }, index=[0])
    return dist

# %% [notebook cell 13]
profile_columnar_distribution(df)

# %% [notebook cell 14]
profile_columnar_distribution(df_jp)

# %% [notebook cell 16]
def plot_top_missing_features (df, n : int):
    cols_missing_rates = df.isna().mean()*100
    top_features = pd.DataFrame({
    'feature': cols_missing_rates.index,   
    'missing_rate': cols_missing_rates.values 
})

    top_features = top_features.sort_values('missing_rate', ascending=False).head(n)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.barplot(data=top_features, y='feature', x='missing_rate')
    plt.axvline(x=80, color='black', linestyle='--', label='80% Threshold')
    plt.xlabel('Missing Rate (%)')
    plt.title(f'Top {n} Features with Highest Missing Rates')
    plt.legend()
    plt.tight_layout()
    plt.show()

# %% [notebook cell 17]
def histogram (df , axis : int):
    assert axis == 0 or axis == 1
    type = "row" if axis == 1 else "column"
    missing = df.isna().mean(axis= axis) * 100
    plt.figure(figsize=(8, 5))
    plt.hist(missing, bins=30, edgecolor='black')
    plt.xlabel(f"Missing rate per {type} (%)")
    plt.ylabel(f"Number of {type}s")
    plt.title(f"Distribution of {type} Missingness")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

# %% [notebook cell 18]
def ecdf (df , axis : int):
    assert axis == 0 or axis == 1
    type = "row" if axis == 1 else "column"
    missing = df.isna().mean(axis= axis) * 100

    x = np.sort(missing)
    y = np.arange(1, len(x) + 1) / len(x)
    
    plt.figure(figsize=(8, 5))
    plt.plot(x, y, linewidth=2)
    plt.xlabel(f"Missing rate per {type} (%)")
    plt.ylabel(f"Cumulative proportion of {type}s")
    plt.title(f"ECDF of {type} Missingness")
    plt.xlim(0, 100)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# %% [notebook cell 20]
plot_top_missing_features(df, 20)

# %% [notebook cell 22]
histogram(df, axis =0)

# %% [notebook cell 24]
ecdf(df, axis =0)

# %% [notebook cell 26]
def profile_rows_missingness (df):
    total_rows = len(df)
    rows_missingness = df.isna().mean(axis=1) 
    rows_missingness = rows_missingness [rows_missingness > 0.0]
    total_rows_missing = len(rows_missingness)
    print (f"Number of rows that have missing values : {total_rows_missing} \nPercentage of rows that have at least one missing value: {total_rows_missing/total_rows* 100}%")

# %% [notebook cell 27]
profile_rows_missingness(df)

# %% [notebook cell 28]
profile_rows_missingness(df_jp)

# %% [notebook cell 30]
def missing_rows_above_threshold (df, threshold: float):
    assert threshold <= 1.0 and threshold >= 0.0 , "threshold must be in range of [0,1]"
    total_rows = len(df)
    rows_missingness = df.isna().mean(axis=1) 

    abov_thsh =  rows_missingness[rows_missingness >= threshold]
    total_abv_thsh_missing_rate_rows = len(abov_thsh)
    print (f"Number of rows that above {threshold*100}% of the row is missing: {total_abv_thsh_missing_rate_rows} \nPercentage of rows that above {threshold*100}% of the row is missing: {total_abv_thsh_missing_rate_rows/total_rows* 100}%")

# %% [notebook cell 31]
missing_rows_above_threshold (df, 0.8)

# %% [notebook cell 32]
missing_rows_above_threshold (df_jp, 0.8)

# %% [notebook cell 34]
missing_rows_above_threshold (df, 0.5)

# %% [notebook cell 35]
missing_rows_above_threshold (df_jp, 0.5)

# %% [notebook cell 37]
def profile_rows_distribution (df) :
    rows_missing_rate = df.isna().mean(axis=1)*100
    dist =pd.DataFrame({
    "mean_missing_rate" :float(rows_missing_rate.mean()),
    "median_missing_rate" :float(rows_missing_rate.median()),
    "std_missing_rate" :float(rows_missing_rate.std()),
    "min_missing_rate": float(rows_missing_rate.min()),
    "max_missing_rate":float(rows_missing_rate.max()),
    "p90_missing_rate":float(rows_missing_rate.quantile(0.90)),
    "p95_missing_rate":float(rows_missing_rate.quantile(0.95)),
    "p99_missing_rate":float(rows_missing_rate.quantile(0.99)),
        
    }, index=[0])
    return dist

# %% [notebook cell 38]
profile_rows_distribution(df)

# %% [notebook cell 39]
profile_rows_distribution(df_jp)

# %% [notebook cell 42]
histogram(df, axis = 1)

# %% [notebook cell 44]
ecdf(df , axis = 1)

# %% [notebook cell 46]
def calculate_missingness_corrs (df):

    # Binary missingness matrix
    missing_matrix = df.isna().astype(int)
    
    # Correlation of missingness patterns
    missing_corr = missing_matrix.corr(method="pearson")
    
    return missing_corr

# %% [notebook cell 47]
missing_corr = calculate_missingness_corrs(df)

# %% [notebook cell 48]
missing_corr

# %% [notebook cell 49]
sns.heatmap(missing_corr)

# %% [notebook cell 50]
