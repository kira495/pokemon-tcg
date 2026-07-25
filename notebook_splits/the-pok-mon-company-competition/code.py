# Extracted from the-pok-mon-company-competition.ipynb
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
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.preprocessing import RobustScaler,StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.decomposition import PCA 
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression,LogisticRegression 
from sklearn.model_selection import train_test_split

# %% [notebook cell 3]
df=pd.read_csv("/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv")
print(df)

# %% [notebook cell 4]
df1=pd.read_csv("/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/JP_Card_Data.csv")
print(df1)

# %% [notebook cell 5]
print(df.info())
print(df1.info())

# %% [notebook cell 6]
#finding missing values
print(df.isnull().sum().sort_values(ascending=False).head())

# %% [notebook cell 7]
print(df1.isnull().sum().sort_values(ascending=False).head())

# %% [notebook cell 8]
target_col="Expansion"
print("drop duplicate value")
df=df.drop_duplicates().reset_index(drop=True)
print(df)

# %% [notebook cell 9]
print(df.columns.tolist())

# %% [notebook cell 10]
import nltk
nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize,sent_tokenize

# %% [notebook cell 11]
#sentence tokenize
df['sentences']=df['Effect Explanation'].astype(str).fillna('').apply(sent_tokenize)

print(df['sentences'])

# %% [notebook cell 12]
#word tokenize
for sentence_list in df['sentences']:
    for sent in sentence_list:
        words=word_tokenize(sent)
        print(words)

# %% [notebook cell 13]
from nltk.corpus import stopwords
nltk.download('stopwords')

# %% [notebook cell 14]
from nltk.tokenize import word_tokenize

word_tokens=[]
for Effect in df['Effect Explanation']:
    tokens=word_tokenize(str(Effect))
    word_tokens.extend(tokens)
word_tokens=[word.lower() for word in word_tokens]
print(word_tokens)

# %% [notebook cell 15]
from nltk.corpus import stopwords
stop_words=set(stopwords.words('english'))

filter_words=[word for word in word_tokens if word not in stop_words]
print(filter_words)

# %% [notebook cell 16]
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer=TfidfVectorizer()

# %% [notebook cell 17]
df['Effect Explanation']=df['Effect Explanation'].fillna('')
tfidf_matrix=vectorizer.fit_transform(df['Effect Explanation'])
print(tfidf_matrix)

# %% [notebook cell 18]
features=vectorizer.get_feature_names_out()
print(features)

# %% [notebook cell 19]
features=vectorizer.get_feature_names_out()
print(features)
dense_matrix=tfidf_matrix.toarray()
print(dense_matrix)

# %% [notebook cell 20]
from sentence_transformers import SentenceTransformer
model=SentenceTransformer('all-MiniLM-L6-v2')

# %% [notebook cell 21]
# [IPython command] !pip install faiss_cpu

import faiss
embeddings=model.encode(df['Effect Explanation'].tolist())
print(embeddings)

dimension=embeddings.shape[1]
index=faiss.IndexFlatL2(dimension)

# %% [notebook cell 22]
model2=SentenceTransformer('all-mpnet-base-v2')
embeddings=model2.encode('Effect Explanation')
print(embeddings)
print(embeddings.shape)

# %% [notebook cell 23]
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,RobustScaler,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# %% [notebook cell 24]
#train test data
X=df.drop(columns=[target_col])
y=df[target_col]

# %% [notebook cell 25]
#feature selection
numeric_feature=X.select_dtypes(include=["int64","float64"]).columns.tolist()
cat_feature=X.select_dtypes(exclude=["int64","float64"]).columns.tolist()

# %% [notebook cell 26]
#preprocess
num_transformer=Pipeline(steps=['imputer',SimpleImputer(strategy="median"),('scaler',RobustScaler())])
cat_transformer=Pipeline(steps=['imputer',SimpleImputer(strategy="most_frequent"),('onehot',OneHotEncoder(handle_unknown="ignore"))])

preprocess=ColumnTransformer(transformers=[("num",num_transformer,numeric_feature),
                                          ("cat",cat_transformer,cat_feature)])

# %% [notebook cell 27]
X=pd.get_dummies(X.astype(str).fillna(0),drop_first=True)
X=X.fillna(0)
y=y.fillna(y.mode()[0])

# %% [notebook cell 28]
X=X.astype(int)

# %% [notebook cell 29]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=41)

# %% [notebook cell 30]
#scaling
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

# %% [notebook cell 31]
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import(accuracy_score,precision_score,recall_score,f1_score,confusion_matrix)
from sklearn.ensemble import RandomForestClassifier

# %% [notebook cell 32]
#model
log_reg=LogisticRegression(max_iter=1000)
log_reg.fit(X_train,y_train)

knn_class=KNeighborsClassifier(n_neighbors=3)
knn_class.fit(X_train,y_train)

dt_class=DecisionTreeClassifier(random_state=41)
dt_class.fit(X_train,y_train)

svc_class=SVC(kernel="linear")
svc_class.fit(X_train,y_train)

# %% [notebook cell 33]
#model evaluation
def model_evaluate(model,X_test,y_test,label):
    y_pred=model.predict(X_test)
    print("="*35)
    print("evaluation model",label)
    print("confusion matrix\n",confusion_matrix(y_test,y_pred))
    print("Accuracy \n",accuracy_score(y_test,y_pred))
    print("Precision\n",precision_score(y_test,y_pred,average="weighted"))
    print("recall\n",recall_score(y_test,y_pred,average="weighted"))
    print("f1 \n",f1_score(y_test,y_pred,average="weighted"))

# %% [notebook cell 34]
#call model evaluation
model_evaluate(log_reg,X_train,y_train,"LogisticRegression")
model_evaluate(knn_class,X_train,y_train,"KNN model")
model_evaluate(dt_class,X_train,y_train,"DecisionTreeClassifier")
model_evaluate(svc_class,X_train,y_train,"SVM Model")

# %% [notebook cell 35]
#VISUALIZATIO
df1=pd.read_csv("/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/JP_Card_Data.csv",encoding="utf-8")
print(df1)

# %% [notebook cell 36]
print(df1.columns.tolist())

# %% [notebook cell 37]
plt.figure(figsize=(12,8))
sns.barplot(x=df1.index,y='HP',data=df1)
plt.xticks(rotation=90)
plt.show()

# %% [notebook cell 38]
plt.figure(figsize=(12,8))
corr=df.corr(numeric_only=True)
sns.heatmap(corr,annot=True)
plt.show()
