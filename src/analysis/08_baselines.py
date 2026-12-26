"""Baselines for the topic model of the full run, scored exactly like BERTopic and LDA in 03_topics_full.py.

K-means on the same Sentence-BERT embeddings (K = number of BERTopic topics, no UMAP, no HDBSCAN, no outliers). Keywords come from the
same class-based TF-IDF as BERTopic, so only the clustering step differs. As a check of the scoring, the saved
BERTopic keywords (results/topic_info.csv) are scored by the same function and should give C_V about 0.701.

It reads the cached embeddings and never re-fits the BERTopic model; nothing in results/ is overwritten except
the new baselines/ folder.
Usage: python src/analysis/08_baselines.py
"""
import importlib
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer

from common import ROOT
from segments_lib import build_segments, log

T3 = importlib.import_module("02_topics")

EMB = ROOT / "data/intermediate/segment_embeddings.npy"
OUT = ROOT / "results/baselines"
K = len(pd.read_csv(ROOT / "results/topic_info.csv"))   # same number of topics as BERTopic and LDA
TOP_N = 10
SEEDS = (42, 7, 123)


def diversity(words):
    allw = [w for ws in words.values() for w in ws]
    return len(set(allw)) / max(1, len(allw))


def ctfidf_words(docs, labels, vec):
    """Class-based TF-IDF as in BERTopic: one document per cluster, tf l1-normalised, idf = log(avg words / count + 1)."""
    ks = sorted(set(labels))
    class_docs = [" ".join(d for d, l in zip(docs, labels) if l == k) for k in ks]
    X = vec.fit_transform(class_docs).astype(np.float64).toarray()
    vocab = np.array(vec.get_feature_names_out())
    tf = X / np.maximum(X.sum(axis=1, keepdims=True), 1)
    idf = np.log(X.sum(axis=1).mean() / np.maximum(X.sum(axis=0), 1) + 1)
    score = tf * idf
    return {k: list(vocab[np.argsort(-score[i])[:TOP_N]]) for i, k in enumerate(ks)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seg, _, _ = build_segments()
    docs = seg.text.tolist()
    emb = np.load(EMB)
    assert len(emb) == len(docs), f"embeddings {len(emb)} vs segments {len(docs)}"
    toks = [T3.tok(d) for d in docs]
    dic = Dictionary(toks)
    dic.filter_extremes(no_below=8, no_above=0.4)
    vec = CountVectorizer(tokenizer=T3.tok, lowercase=False, ngram_range=(1, 2), min_df=1, max_df=1.0, token_pattern=None)

    def score(words):
        return T3.cv_coherence(list(words.values()), toks, dic), diversity(words)

    rows = []
    info = pd.read_csv(ROOT / "results/topic_info.csv")
    bt = {int(r.topic): [w.strip() for w in r.top_words.split(",")] for r in info.itertuples()}
    cv, dv = score(bt)
    log(f"check, saved BERTopic keywords: C_V {cv:.3f}, diversity {dv:.3f} (expected about 0.699 / 0.665)")
    rows.append(dict(model="BERTopic, outliers reassigned (saved keywords, scoring check)", seed="", n_topics=len(bt),
                     coherence_cv=cv, topic_diversity=dv, smallest_cluster="", largest_cluster=""))

    for seed in SEEDS:
        km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(emb)
        words = ctfidf_words(docs, km.labels_.tolist(), vec)
        cv, dv = score(words)
        sizes = np.bincount(km.labels_)
        log(f"K-means K={K} seed {seed}: C_V {cv:.3f}, diversity {dv:.3f}, cluster sizes {sizes.min()}-{sizes.max()}")
        rows.append(dict(model="K-means on the same embeddings", seed=seed, n_topics=K, coherence_cv=cv,
                         topic_diversity=dv, smallest_cluster=int(sizes.min()), largest_cluster=int(sizes.max())))
        if seed == SEEDS[0]:
            pd.DataFrame({"k": list(words), "n_segments": sizes, "top_words": [", ".join(w) for w in words.values()]}
                         ).to_csv(OUT / "kmeans_topics.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "baseline_kmeans.csv", index=False)
    log("done; wrote results/baselines/baseline_kmeans.csv")


if __name__ == "__main__":
    main()
