"""BERTopic (main) + LDA (baseline) on 1-minute transcript segments, with C_V coherence.

Outputs: data/intermediate/segment_topics.parquet, topic_info.csv, topic_model_comparison.csv
Usage: python src/analysis/02_topics.py
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import re

import numpy as np
import pandas as pd
from bertopic import BERTopic
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from common import ROOT

INTER = ROOT / "data/intermediate"
SEED = 42
# chosen by results/embedding_comparison.csv: highest C_V (0.706 vs 0.674 e5-small, 0.653 MiniLM) and topic diversity on 60 s segments
EMB_MODEL = "firqaaa/indo-sentence-bert-base"

STOP = set("""
yang dan di ke dari ini itu untuk dengan pada adalah juga atau tidak ada akan sudah belum bisa dapat karena jadi
kalau kalo kan nih tuh dong sih deh lah kok loh ya yah oh eh nah gitu gini gimana bagaimana apa siapa kapan dimana
saya aku gua gue lu lo kamu anda kita kami mereka dia nya lagi udah udh aja saja cuma cuman hanya banget bgt sangat
sekali lebih paling masih mau pengen ingin harus perlu boleh jangan bukan tapi tetapi namun sama kayak seperti
macam gitu begitu terus trus lalu kemudian habis abis sebelum setelah sampai sampe sama-sama dulu nanti tadi
dalam oleh sebagai para si sebuah suatu setiap semua seluruh banyak beberapa sedikit satu dua tiga empat lima
iya enggak nggak gak ga engga tau tahu lihat liat kasih ngasih kayaknya mungkin emang memang ternyata padahal
jadinya makanya soalnya misalnya contohnya sih ya-ya oke okay ok yes the and of to is in it you that we
bro bang kak mas mba mbak pak bu om tante guys gaes teman temen-temen halo hai selamat pagi siang malam
podcast video channel subscribe like komen share bell musik
punya dibilang bilang ngomong omong kata nih-ya nanti-ya ketika waktu hal sesuatu yaitu yakni dimana-mana
orang kali kok-ya dah d lah-ya mah mah-ya tuh-ya gitu-ya tu pun lho wah hmm hmmm eh-ya
sini sebenarnya sekarang betul heeh menurut pasti masuk kalian temanteman teman-teman bahas kemarin berarti misalkan
secara sekitar benar baru engak bikin buat mulai thank semuanya hari ini-ya naik-turun benar-benar gimana-gimana
tahun bulan minggu tanggal jam berapa sebetulnya sebetul bener banget-ya makin kayanya sebut disebut dibahas
langsung kasih tanya ditanya jawab terima kasih makasih sampai jumpa salam kurniawan lupa subscribe
mtrade toktok kenapa saat udah lah gua-gua kita-kita sahamsaham mantap bagus tentu tentunya akhirnya ketemu
maksudnya artinya intinya pokoknya cuma-cuma sedang lagi-lagi bakal bakalan kali-kali coba mari ayo yuk
""".split())
TOKEN = re.compile(r"[a-zA-Z]{3,}")


def tok(t):
    return [w for w in TOKEN.findall(t.lower()) if w not in STOP]


def cv_coherence(topics_words, texts_tok, dictionary):
    topics_words = [[w for w in ws if w in dictionary.token2id] for ws in topics_words]
    topics_words = [ws for ws in topics_words if len(ws) >= 3]
    return CoherenceModel(topics=topics_words, texts=texts_tok, dictionary=dictionary, coherence="c_v",
                          processes=1).get_coherence()


def main():
    seg = pd.read_parquet(INTER / "segments.parquet")
    vid = pd.read_parquet(INTER / "video_relevance.parquet")
    keep = set(vid.video_id[vid.relevant_to_indonesian_equities])
    seg = seg[seg.video_id.isin(keep) & (seg.n_market_terms >= 1)].reset_index(drop=True)
    docs = seg.text.tolist()
    print(f"segments for topic modelling: {len(docs)} from {seg.video_id.nunique()} videos", flush=True)

    cache = INTER / ("segment_embeddings_" + EMB_MODEL.split("/")[-1] + ".npy")
    if cache.exists() and len(np.load(cache, mmap_mode="r")) == len(docs):
        emb = np.load(cache)
    else:
        st = SentenceTransformer(EMB_MODEL, device="cuda")
        st.max_seq_length = 256
        emb = st.encode(docs, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        np.save(cache, emb)
    print("embeddings", emb.shape, flush=True)

    vec = CountVectorizer(tokenizer=tok, lowercase=False, ngram_range=(1, 2), min_df=1, max_df=1.0, token_pattern=None)
    toks = [tok(d) for d in docs]
    dic = Dictionary(toks)
    dic.filter_extremes(no_below=8, no_above=0.4)

    def fit(nn, mcs, ms):
        bt = BERTopic(
            embedding_model=None,
            umap_model=UMAP(n_neighbors=nn, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED, low_memory=True),
            hdbscan_model=HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean",
                                  cluster_selection_method="leaf", prediction_data=True),
            vectorizer_model=vec, top_n_words=12, calculate_probabilities=False, verbose=False)
        topics, _ = bt.fit_transform(docs, embeddings=emb)
        return bt, np.array(topics)

    # small grid; choose by C_V among fits with 15-60 topics (documented in the topic_grid.csv)
    grid, best = [], None
    for nn in (30,):
        for mcs in (60, 120, 180):   # 120 = ~2 h of speech per cluster
            bt, topics = fit(nn, mcs, 5)
            words = {t: [w for w, _ in bt.get_topic(t)] for t in set(topics) if t != -1}
            K = len(words)
            c = cv_coherence(list(words.values()), toks, dic) if K >= 2 else float("nan")
            grid.append(dict(n_neighbors=nn, min_cluster_size=mcs, n_topics=K, outlier_share=float((topics == -1).mean()),
                             coherence_cv=c))
            print(grid[-1], flush=True)
            if 15 <= K <= 60 and (best is None or c > best[0]):
                best = (c, bt, topics, nn, mcs)
    pd.DataFrame(grid).to_csv(INTER / "topic_grid.csv", index=False)
    if best is None:
        raise SystemExit("no grid cell produced 15-60 topics; widen the grid")
    c_bt, bt, topics, nn, mcs = best
    raw_out = float((topics == -1).mean())
    print(f"chosen: n_neighbors={nn}, min_cluster_size={mcs}, C_V={c_bt:.3f}, outliers {raw_out:.1%}", flush=True)
    topics2 = np.array(bt.reduce_outliers(docs, topics.tolist(), strategy="embeddings", embeddings=emb))
    bt.update_topics(docs, topics=topics2.tolist(), vectorizer_model=vec, top_n_words=12)
    seg["topic"] = topics2
    seg["topic_was_outlier"] = topics == -1

    info = bt.get_topic_info()
    tw = {t: [w for w, _ in bt.get_topic(t)] for t in info.Topic if t != -1}
    info["top_words"] = info.Topic.map(lambda t: ", ".join(tw.get(t, [])[:10]))

    c_bt = cv_coherence(list(tw.values()), toks, dic)   # recomputed after outlier reassignment
    print(f"BERTopic C_V after outlier reassignment = {c_bt:.3f}", flush=True)

    # LDA baseline with the same K
    K = len(tw)
    corpus = [dic.doc2bow(t) for t in toks]
    lda = LdaModel(corpus=corpus, id2word=dic, num_topics=K, random_state=SEED, passes=8, iterations=100,
                   alpha="auto", eta="auto", chunksize=2000)
    lda_words = [[w for w, _ in lda.show_topic(k, 12)] for k in range(K)]
    c_lda = cv_coherence(lda_words, toks, dic)
    print(f"LDA (K={K}) C_V = {c_lda:.3f}", flush=True)
    pd.DataFrame({"k": range(K), "top_words": [", ".join(w[:10]) for w in lda_words]}).to_csv(
        INTER / "lda_topics.csv", index=False, encoding="utf-8")

    seg.drop(columns=["text"]).to_parquet(INTER / "segment_topics.parquet", index=False)
    info.to_csv(INTER / "topic_info.csv", index=False, encoding="utf-8")
    pd.DataFrame([
        dict(model="BERTopic", n_topics=K, coherence_cv=c_bt, outlier_share_before_reassignment=raw_out),
        dict(model="LDA", n_topics=K, coherence_cv=c_lda, outlier_share_before_reassignment=np.nan),
    ]).to_csv(INTER / "topic_model_comparison.csv", index=False)
    print(info[["Topic", "Count", "top_words"]].to_string(max_colwidth=90), flush=True)


if __name__ == "__main__":
    main()
