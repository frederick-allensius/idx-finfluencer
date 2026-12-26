"""Topic model on all pulled transcripts.

  - every one-minute segment of every collected video is modelled, with no keyword relevance filter;
    relevance is decided per topic, through the coders' non-market label
  - min_cluster_size grid around 120 (two hours of speech), chosen by C_V among solutions with 15-60 topics
  - topic diversity next to C_V, the raw outlier share, and stability across two UMAP seeds
  - LDA baseline with the same K, compared on C_V and diversity
  - topic reduction is tested (BERTopic nr_topics) instead of assumed
  - coding sheets for the two coders (keywords and sample segments per topic)
Everything is written to data/intermediate/ and results/.
UMAP depends only on the seed and n_neighbors, so it is computed once per seed and reused for every
min_cluster_size (the Fixed class below hands the stored reduction to BERTopic).
Usage: python src/analysis/03_topics_full.py
"""
import importlib
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from bertopic import BERTopic
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from umap import UMAP

from common import ROOT

C2 = importlib.import_module("01_corpus")
T3 = importlib.import_module("02_topics")

OUT_I = ROOT / "data/intermediate"
OUT_R = ROOT / "results"
EMB_MODEL = T3.EMB_MODEL
SEEDS = (42, 7)
NN = 30
GRID_MCS = (60, 120, 180, 240)
K_RANGE = (15, 60)
TOP_N = 10            # words per topic for C_V and diversity, as in results/embedding_comparison.csv
REDUCE_TO = (15, 20, 30, "auto")
N_SAMPLES = 6         # sample segments per topic on the coding sheet
MAX_SEQ = 256


from segments_lib import build_segments, log  # noqa: E402  (shared with 04_labelling_kit.py)


class Fixed:
    """Stands in for UMAP inside BERTopic when the 5-d reduction has already been computed."""

    def __init__(self, Z):
        self.Z = Z

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if len(X) != len(self.Z):
            raise ValueError("stored reduction used on a different set of documents")
        return self.Z


def embed(docs):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = SentenceTransformer(EMB_MODEL, device=device)
    st.max_seq_length = MAX_SEQ
    lens = np.array([len(x) for x in st.tokenizer(docs, add_special_tokens=True, truncation=False)["input_ids"]])
    cache = OUT_I / "segment_embeddings.npy"
    if cache.exists() and len(np.load(cache, mmap_mode="r")) == len(docs):
        log("embeddings from cache")
        return np.load(cache), lens, device, float("nan")
    t0, parts, step = time.time(), [], 4000
    for i in range(0, len(docs), step):
        parts.append(st.encode(docs[i:i + step], batch_size=64, show_progress_bar=False, normalize_embeddings=True))
        log(f"embedded {min(i + step, len(docs))}/{len(docs)} on {device}")
    emb = np.vstack(parts).astype(np.float32)
    np.save(cache, emb)
    return emb, lens, device, time.time() - t0


def top_words(bt, topics):
    return {t: [w for w, _ in bt.get_topic(t)][:TOP_N] for t in sorted(set(topics)) if t != -1}


def diversity(words):
    allw = [w for ws in words.values() for w in ws]
    return len(set(allw)) / max(1, len(allw))


def main():
    OUT_I.mkdir(parents=True, exist_ok=True)
    OUT_R.mkdir(parents=True, exist_ok=True)
    seg, n_short, n_missing = build_segments()
    docs = seg.text.tolist()
    emb, lens, device, emb_secs = embed(docs)
    log("embeddings", emb.shape)

    toks = [T3.tok(d) for d in docs]
    dic = Dictionary(toks)
    dic.filter_extremes(no_below=8, no_above=0.4)
    vec = CountVectorizer(tokenizer=T3.tok, lowercase=False, ngram_range=(1, 2), min_df=1, max_df=1.0, token_pattern=None)

    def metrics(words):
        K = len(words)
        cv = T3.cv_coherence(list(words.values()), toks, dic) if K >= 2 else float("nan")
        return K, cv, diversity(words)

    Z = {}
    for seed in SEEDS:
        t0 = time.time()
        Z[seed] = UMAP(n_neighbors=NN, n_components=5, min_dist=0.0, metric="cosine",
                       random_state=seed, low_memory=True).fit_transform(emb)
        log(f"UMAP seed {seed} done in {time.time() - t0:.0f}s")

    def fit(seed, mcs, nr_topics=None):
        bt = BERTopic(embedding_model=None, umap_model=Fixed(Z[seed]),
                      hdbscan_model=HDBSCAN(min_cluster_size=mcs, min_samples=5, metric="euclidean",
                                            cluster_selection_method="leaf", prediction_data=True),
                      vectorizer_model=vec, top_n_words=TOP_N, nr_topics=nr_topics,
                      calculate_probabilities=False, verbose=False)
        topics, _ = bt.fit_transform(docs, embeddings=emb)
        return bt, np.array(topics)

    # 1. grid on min_cluster_size (seed 42), choose by C_V among 15-60 topics
    grid, best = [], None
    for mcs in GRID_MCS:
        bt, topics = fit(SEEDS[0], mcs)
        K, cv, div = metrics(top_words(bt, topics))
        grid.append(dict(seed=SEEDS[0], min_cluster_size=mcs, n_topics=K, outlier_share=float((topics == -1).mean()),
                         coherence_cv=cv, topic_diversity=div, eligible=K_RANGE[0] <= K <= K_RANGE[1]))
        log(grid[-1])
        pd.DataFrame(grid).to_csv(OUT_R / "topic_grid.csv", index=False)
        if K_RANGE[0] <= K <= K_RANGE[1] and (best is None or cv > best[0]):
            best = (cv, mcs, bt, topics)
    if best is None:
        raise SystemExit("no grid cell produced 15-60 topics; widen GRID_MCS")
    _, mcs, bt, topics = best
    words42 = top_words(bt, topics)
    log(f"chosen min_cluster_size={mcs}")

    # 2. stability across seeds: same min_cluster_size, second UMAP seed
    bt7, topics7 = fit(SEEDS[1], mcs)
    words7 = top_words(bt7, topics7)
    K7, cv7, div7 = metrics(words7)
    both = (topics != -1) & (topics7 != -1)

    def best_jaccard(a, b):
        return float(np.mean([max(len(set(x) & set(y)) / len(set(x) | set(y)) for y in b.values()) for x in a.values()]))

    stab = pd.DataFrame([
        dict(seed=SEEDS[0], min_cluster_size=mcs, n_topics=len(words42), outlier_share=float((topics == -1).mean()),
             coherence_cv=grid[GRID_MCS.index(mcs)]["coherence_cv"], topic_diversity=diversity(words42)),
        dict(seed=SEEDS[1], min_cluster_size=mcs, n_topics=K7, outlier_share=float((topics7 == -1).mean()),
             coherence_cv=cv7, topic_diversity=div7),
    ])
    stab_pair = dict(ari_all=adjusted_rand_score(topics, topics7), nmi_all=normalized_mutual_info_score(topics, topics7),
                     ari_clustered_in_both=adjusted_rand_score(topics[both], topics7[both]),
                     nmi_clustered_in_both=normalized_mutual_info_score(topics[both], topics7[both]),
                     share_clustered_in_both=float(both.mean()),
                     mean_best_keyword_jaccard_42_to_7=best_jaccard(words42, words7),
                     mean_best_keyword_jaccard_7_to_42=best_jaccard(words7, words42))
    stab.to_csv(OUT_R / "topic_stability.csv", index=False)
    pd.Series(stab_pair).to_csv(OUT_R / "topic_stability_pair.csv", header=["value"])
    log("stability", stab_pair)

    # 3. topic reduction is tested, not assumed
    red = []
    for t in REDUCE_TO:
        if t != "auto" and t >= len(words42):
            continue
        btr, topr = fit(SEEDS[0], mcs, nr_topics=t)
        K, cv, div = metrics(top_words(btr, topr))
        red.append(dict(nr_topics=str(t), n_topics=K, outlier_share=float((topr == -1).mean()), coherence_cv=cv, topic_diversity=div))
        log(red[-1])
        del btr
    red.insert(0, dict(nr_topics="none (chosen model)", n_topics=len(words42), outlier_share=float((topics == -1).mean()),
                       coherence_cv=grid[GRID_MCS.index(mcs)]["coherence_cv"], topic_diversity=diversity(words42)))
    pd.DataFrame(red).to_csv(OUT_R / "topic_reduction.csv", index=False)

    # 4. outliers reassigned to the nearest topic by embedding similarity
    raw_topics = topics.copy()
    topics_r = np.array(bt.reduce_outliers(docs, topics.tolist(), strategy="embeddings", embeddings=emb))
    bt.update_topics(docs, topics=topics_r.tolist(), vectorizer_model=vec, top_n_words=TOP_N)
    words_r = top_words(bt, topics_r)
    K, cv_r, div_r = metrics(words_r)
    log(f"after reassignment: C_V {cv_r:.3f}, diversity {div_r:.3f}")

    # 5. LDA baseline with the same K
    t0 = time.time()
    corpus = [dic.doc2bow(t) for t in toks]
    lda = LdaModel(corpus=corpus, id2word=dic, num_topics=K, random_state=SEEDS[0], passes=8, iterations=100,
                   alpha="auto", eta="auto", chunksize=2000)
    lda_words = {k: [w for w, _ in lda.show_topic(k, TOP_N)] for k in range(K)}
    _, cv_lda, div_lda = metrics(lda_words)
    log(f"LDA K={K}: C_V {cv_lda:.3f}, diversity {div_lda:.3f} ({time.time() - t0:.0f}s)")
    pd.DataFrame({"k": list(lda_words), "top_words": [", ".join(w) for w in lda_words.values()]}).to_csv(
        OUT_R / "lda_topics.csv", index=False, encoding="utf-8")
    pd.DataFrame([
        dict(model="BERTopic, outliers left out", n_topics=K, coherence_cv=grid[GRID_MCS.index(mcs)]["coherence_cv"],
             topic_diversity=diversity(words42), outlier_share=float((raw_topics == -1).mean())),
        dict(model="BERTopic, outliers reassigned", n_topics=K, coherence_cv=cv_r, topic_diversity=div_r, outlier_share=0.0),
        dict(model="LDA", n_topics=K, coherence_cv=cv_lda, topic_diversity=div_lda, outlier_share=np.nan),
    ]).to_csv(OUT_R / "topic_model_comparison.csv", index=False)

    # 6. topic table and segment assignments
    seg["topic"] = topics_r
    seg["topic_raw"] = raw_topics
    seg.drop(columns=["text"]).to_parquet(OUT_I / "segment_topics.parquet", index=False)
    g = seg.groupby("topic")
    info = pd.DataFrame({
        "n_segments": g.size(),
        "n_segments_raw": seg[seg.topic_raw != -1].groupby("topic_raw").size(),
        "n_videos": g.video_id.nunique(),
        "n_influencers": g.influencer.nunique(),
        "top_influencer_share": g.influencer.agg(lambda s: s.value_counts(normalize=True).iloc[0]),
    }).fillna(0)
    info["share"] = info.n_segments / info.n_segments.sum()
    info["top_words"] = [", ".join(words_r.get(t, [])) for t in info.index]
    info = info.sort_values("n_segments", ascending=False)
    info.index.name = "topic"
    info.to_csv(OUT_R / "topic_info.csv", encoding="utf-8")

    # 7. coding sheets: one per coder, labelled independently (kappa is computed afterwards)
    rng = np.random.default_rng(0)
    rows = []
    for t in info.index:
        core = seg.index[seg.topic_raw == t].to_numpy()
        pick = rng.choice(core, size=min(N_SAMPLES, len(core)), replace=False)
        row = dict(topic=t, n_segments=int(info.loc[t, "n_segments"]), share_pct=round(100 * info.loc[t, "share"], 2),
                   keywords=info.loc[t, "top_words"])
        for j, i in enumerate(pick, 1):
            row[f"sample_{j}"] = f"[{seg.influencer[i]} | {seg.published[i]:%Y-%m-%d}] " + seg.text[i][:400]
        row.update(narrative_label="", group="", notes="")
        rows.append(row)
    sheet = pd.DataFrame(rows)
    for coder in ("A", "B"):
        sheet.to_csv(OUT_R / f"coding_sheet_coder_{coder}.csv", index=False, encoding="utf-8-sig")

    # 8. descriptive shares before labelling: by quarter and by influencer, each influencer weighted equally
    seg["quarter"] = seg.published.dt.to_period("Q").astype(str)
    per = seg.groupby(["quarter", "influencer", "topic"]).size().unstack(fill_value=0)
    per = per.div(per.sum(axis=1), axis=0)
    per.groupby(level="quarter").mean().to_csv(OUT_R / "topic_share_by_quarter.csv")
    seg.groupby(["influencer", "topic"]).size().unstack(fill_value=0).pipe(
        lambda d: d.div(d.sum(axis=1), axis=0)).to_csv(OUT_R / "topic_share_by_influencer.csv")

    summary = dict(n_videos=int(seg.video_id.nunique()), n_segments=len(seg), n_words=int(seg.text.str.split().str.len().sum()),
                   n_influencers=int(seg.influencer.nunique()), short_videos_dropped=n_short, missing_files=n_missing,
                   share_segments_over_256_tokens=float((lens > MAX_SEQ).mean()), median_tokens=float(np.median(lens)),
                   embedding_model=EMB_MODEL, device=device, embed_seconds=emb_secs, chosen_min_cluster_size=mcs,
                   n_topics=K, raw_outlier_share=float((raw_topics == -1).mean()))
    (OUT_R / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("summary", summary)
    print(info[["n_segments", "share", "n_influencers", "top_words"]].head(40).to_string(max_colwidth=80), flush=True)


if __name__ == "__main__":
    main()
