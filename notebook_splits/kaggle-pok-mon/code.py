# Extracted from kaggle-pok-mon.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt
import seaborn as sns
# [IPython command] %matplotlib inline

#Two lines Required to Plot Plotly
import plotly.io as pio
pio.renderers.default = 'iframe'

import plotly.graph_objs as go
import plotly.offline as py
import plotly.express as px

#Ignore warnings
import warnings
warnings.filterwarnings('ignore')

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

# %% [notebook cell 6]
df = pd.read_csv('/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/JP_Card_Data.csv')
df.tail(2)

# %% [notebook cell 7]
df1.info()

# %% [notebook cell 8]
df1 = pd.read_csv('/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv')
df1.tail(2)

# %% [notebook cell 10]
# Ken Toda https://www.kaggle.com/code/rentoda/starter-japanese-names-with-gender-extended/notebook

# [IPython command] !wget -q https://github.com/googlefonts/noto-cjk/raw/main/Sans/OTF/Japanese/NotoSansCJKjp-Regular.otf -O /tmp/NotoSansCJK.otf
font_path = "/tmp/NotoSansCJK.otf"
from wordcloud import WordCloud

# %% [notebook cell 11]
#Code by Jiazhen Xi https://www.kaggle.com/code/johnfarrell/chinese-news-wordcloud-eda/notebook

import matplotlib.font_manager as fm

prop = fm.FontProperties(fname=font_path)

# %% [notebook cell 12]
df['Card Name'].value_counts()

# %% [notebook cell 13]
#By Pedro Andrade https://www.kaggle.com/code/pbizil/datahackers-managers-radiografia-dos-gestores

card_counts = df["カード名"].value_counts().head(10)#Try different values of head
sns.set(style="white")
plt.figure(figsize=(8, 6))
#x=type_counts.index, y=loc_counts.values
ax = sns.barplot(x=card_counts.index, y=card_counts.values, color=sns.color_palette("Greens", n_colors=5)[3])
plt.title("Pokémon Cards", fontsize=16)
plt.xlabel("Tags", fontsize=12)
plt.ylabel("Frequency", fontsize=12)
plt.xticks(rotation=45, fontsize=11, fontproperties=prop)
plt.yticks(fontsize=11)
sns.despine()

#+2 is good if chart is vertical. +20 worked for horizontal
for i, v in enumerate(card_counts.values):
    ax.text(i, v + 2, str(v), ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()

# %% [notebook cell 14]
#By SRK https://www.kaggle.com/code/sudalairajkumar/simple-exploration-notebook-qiqc

from wordcloud import WordCloud, STOPWORDS

# Thanks : https://www.kaggle.com/aashita/word-clouds-of-various-shapes ##
def plot_wordcloud(text, mask=None, max_words=200, max_font_size=100, figure_size=(24.0,16.0), 
                   title = None, title_size=40, image_color=False):
    stopwords = set(STOPWORDS)
    more_stopwords = {'one', 'br', 'Po', 'th', 'sayi', 'fo', 'Unknown'}
    stopwords = stopwords.union(more_stopwords)

    wordcloud = WordCloud(background_color='white',
                    colormap='Reds',      
                    font_path=font_path,      
                    stopwords = stopwords,
                    max_words = max_words,
                    max_font_size = max_font_size, 
                    random_state = 42,
                    width=800, 
                    height=400,
                    mask = mask)
    wordcloud.generate(str(text))
    
    plt.figure(figsize=figure_size)
    if image_color:
        image_colors = ImageColorGenerator(mask);
        plt.imshow(wordcloud.recolor(color_func=image_colors), interpolation="bilinear");
        plt.title(title, fontdict={'size': title_size,  
                                  'verticalalignment': 'bottom'})
    else:
        plt.imshow(wordcloud);
        plt.title(title, fontdict={'size': title_size, 'color': 'black', 
                                  'verticalalignment': 'bottom'})
    plt.axis('off');
    plt.tight_layout()  
    
plot_wordcloud(df["効果の説明"], title="Effect Explanations")

# %% [notebook cell 16]
# Fill up missing values in non-numerical columns
df['効果の説明'] = df['効果の説明'].fillna("効果の説明")

# %% [notebook cell 18]
# 1. Convert the pandas series to raw text, which removes the 'dtype', 'Length', and 'Name'
text_data = ' '.join(df['効果の説明'].astype(str))

# 2. Generate the WordCloud
wordcloud = WordCloud(background_color='white',
                    color_func=lambda *args, **kwargs: "red", width=800, height=400, font_path=font_path).generate(text_data)

# 3. Display the WordCloud
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off') 
plt.title('効果の説明 - Effect Explanation',fontproperties=prop, color='#DC143C')
plt.show()

# %% [notebook cell 19]
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator
import time

from pathlib import Path
from wordcloud import WordCloud
from collections import Counter

# %% [notebook cell 20]
#https://seaborn.pydata.org/generated/seaborn.color_palette.html
#Harish Vutukuri https://www.kaggle.com/code/harishvutukuri/chaai-quick-eda/notebook

train_corpus = df['効果の説明']
#test_corpus = test_df['context']

def get_top_n_unigram(corpus, n=None):
    vec = CountVectorizer().fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq =sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:n]

def get_top_n_bigram(corpus, n=None):
    vec = CountVectorizer(ngram_range=(2, 2)).fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq =sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:n]

def get_top_n_trigram(corpus, n=None):
    vec = CountVectorizer(ngram_range=(3, 3)).fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq =sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:n]

def plot_top_n(corpus: list, title: str = None):
    df = pd.DataFrame(corpus, columns=['word','freq'])
    plt.figure(figsize=(16, 8))
    ax = sns.barplot(x='freq', y='word', data=df, facecolor=(0, 0, 0, 0), linewidth=2, edgecolor=sns.color_palette("rainbow", 20))
    ax.bar_label(ax.containers[0], padding=5) #To change colors https://seaborn.pydata.org/generated/seaborn.color_palette.html
       
    plt.title(title)
    plt.xlabel("Frequency")
    
    plt.yticks(fontproperties=prop) ## Worked to plot japanese characters on y-axis 
    plt.yticks()
    plt.show()

# %% [notebook cell 22]
plot_top_n(get_top_n_unigram(train_corpus, 20), title="Top 20 Unigrams")

# %% [notebook cell 24]
plot_top_n(get_top_n_bigram(train_corpus, 20), title="Top 20 Bigrams")

# %% [notebook cell 26]
plot_top_n(get_top_n_trigram(train_corpus, 20), title="Top 20 Trigrams")
