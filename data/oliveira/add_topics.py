import os
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

os.makedirs("cleaned_new", exist_ok=True)

train = pd.read_csv("cleaned_old/oliveiraTrain.csv")
val = pd.read_csv("cleaned_old/oliveiraVal.csv")
test = pd.read_csv("cleaned_old/oliveiraTest.csv")

ts_pattern = re.compile(r"^\d{2}/\d{2}/\d{4} às [^\r\n]+[\r\n]+")
clean_fn = lambda s: ts_pattern.sub("", str(s)).strip()

train_text = train["sample"].apply(clean_fn).tolist()
val_text = val["sample"].apply(clean_fn).tolist()
test_text = test["sample"].apply(clean_fn).tolist()

model = SentenceTransformer("cnmoro/portuguese-bge-m3")

train_emb = model.encode(train_text, normalize_embeddings=True, show_progress_bar=True)
val_emb = model.encode(val_text, normalize_embeddings=True, show_progress_bar=True)
test_emb = model.encode(test_text, normalize_embeddings=True, show_progress_bar=True)

kmeans = KMeans(n_clusters=10, random_state=42, n_init=20)
train["topic_id"] = kmeans.fit_predict(train_emb)
val["topic_id"] = kmeans.predict(val_emb)
test["topic_id"] = kmeans.predict(test_emb)

train.to_csv("cleaned/oliveiraTrain.csv", index=False)
val.to_csv("cleaned/oliveiraVal.csv", index=False)
test.to_csv("cleaned/oliveiraTest.csv", index=False)

tfidf = TfidfVectorizer(max_features=5000, min_df=3, max_df=0.35)
X = tfidf.fit_transform(train_text).toarray()
terms = np.array(tfidf.get_feature_names_out())

for cid in range(10):
    idx = train["topic_id"] == cid
    top_words = terms[np.argsort(X[idx].mean(axis=0))[::-1][:10]]
    print(f"Topic {cid} (n={idx.sum()}): {', '.join(top_words)}")