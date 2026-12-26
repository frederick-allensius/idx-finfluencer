"""Extra topic-model analyses: how well separated the topics are and how concentrated each topic is on few influencers.

Reads the full run (embeddings, topics, segments, verification answers) and writes
results/topic_extra/*.csv, topic_extra.json and umap2d.npy.
  1. 2-D UMAP map of all segments (core coloured by narrative group, reassigned/outlier grey)
  2. centroid cosine similarity between topics (core segments), within vs between narrative groups
  3. silhouette of the core segments (cosine, sample)
  4. distance of reassigned outliers to their assigned topic centroid vs core segments, and fit rate by similarity quintile
  5. per-topic concentration across influencers (effective number, top share)
  6. segment length: core vs reassigned
Needs data/intermediate/segment_embeddings.npy (written by 03_topics_full.py, not stored in the repository).
Usage: python src/analysis/11_topic_extra.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/analysis"))
import run_lib as L  # noqa: E402

RUN = L.RUNS["full"]
OUT = ROOT / "results/topic_extra"
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / "data/intermediate"

st = pd.read_parquet(D / "segment_topics.parquet")
sg = pd.read_parquet(D / "segments.parquet")
emb = np.load(D / "segment_embeddings.npy").astype(np.float32)
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
assert len(st) == len(sg) == len(emb)
lab = pd.read_csv(RUN.labels, dtype={"topic": int}, encoding="utf-8-sig").fillna("").rename(columns={RUN.label_col: "narrative"})[["topic", "narrative"]]
st = st.merge(lab, on="topic", how="left")
core = (st.topic_raw.values != -1)
topic = st.topic.values
res = {"n": int(len(st)), "core": int(core.sum()), "core_share": float(core.mean())}

# --- 4. centroid similarity ------------------------------------------------
tops = sorted(np.unique(topic))
cent = np.vstack([emb[core & (topic == t)].mean(0) for t in tops])
cent /= np.linalg.norm(cent, axis=1, keepdims=True)
sim = cent @ cent.T
pd.DataFrame(sim, index=tops, columns=tops).to_csv(OUT / "centroid_similarity.csv")
grp = st.groupby("topic").narrative.agg(lambda s: s.mode().iat[0]).reindex(tops)
grp.to_csv(OUT / "topic_group.csv")
same = np.equal.outer(grp.values, grp.values) & ~np.eye(len(tops), dtype=bool)
diff = ~np.equal.outer(grp.values, grp.values)
res["centroid_sim_within_group"] = float(sim[same].mean())
res["centroid_sim_between_group"] = float(sim[diff].mean())

# --- cosine of every segment to its assigned topic centroid ----------------
idx = {t: i for i, t in enumerate(tops)}
ci = np.array([idx[t] for t in topic])
cos_own = np.einsum("ij,ij->i", emb, cent[ci])
st["cos_own"] = cos_own
res["cos_own_core_mean"] = float(cos_own[core].mean())
res["cos_own_reassigned_mean"] = float(cos_own[~core].mean())
# best other centroid margin
allcos = emb @ cent.T
srt = np.sort(allcos, axis=1)
res["margin_core_mean"] = float((srt[core, -1] - srt[core, -2]).mean())
res["margin_reassigned_mean"] = float((srt[~core, -1] - srt[~core, -2]).mean())

# --- fit rate by similarity quintile (reassigned segments in the verification sample) -----
v = pd.read_parquet(RUN.out / "verification/deepseek/segment_verification_sample.parquet")
v = v[v.answered.notna()].copy()
v["segment_id"] = v.video_id + ":" + v.seg_idx.astype(str)
st["segment_id"] = st.video_id + ":" + st.seg_idx.astype(str)
v = v.merge(st[["segment_id", "cos_own"]], on="segment_id", how="left")
v["fit"] = (v.fits == "yes").astype(int)
o = v[v.was_outlier].copy()
o["q"] = pd.qcut(o.cos_own, 5, labels=False)
qt = o.groupby("q").agg(n=("fit", "size"), fit=("fit", "mean"), cos_lo=("cos_own", "min"), cos_hi=("cos_own", "max"))
qt.to_csv(OUT / "fit_by_similarity_quintile.csv")
res["fit_by_quintile"] = qt.fit.round(3).tolist()
res["quintile_cos_range"] = [[round(a, 3), round(b, 3)] for a, b in zip(qt.cos_lo, qt.cos_hi)]
from scipy.stats import spearmanr  # noqa: E402
res["spearman_cos_fit_reassigned"] = float(spearmanr(o.cos_own, o.fit)[0])

# --- per-topic fit (sample) and concentration ----------------------------------
pt = pd.read_csv(RUN.out / "verification/deepseek/precision_by_topic.csv")
conc = []
for t in tops:
    s = st[st.topic == t]
    p = s.influencer.value_counts(normalize=True).values
    conc.append(dict(topic=t, group=grp[t], n=len(s), n_core=int((s.topic_raw != -1).sum()), n_inf=len(p), top_share=p[0],
                     eff_inf=1 / (p ** 2).sum()))
conc = pd.DataFrame(conc).set_index("topic")
conc.to_csv(OUT / "topic_concentration.csv")
res["eff_inf_median"] = float(conc.eff_inf.median())
res["topics_eff_inf_below_3"] = int((conc.eff_inf < 3).sum())
res["topics_top_share_over_half"] = int((conc.top_share > 0.5).sum())

# --- segment length -------------------------------------------------------------------
wl = sg.text.str.split().str.len().values
res["words_core_mean"], res["words_reassigned_mean"] = float(wl[core].mean()), float(wl[~core].mean())
res["words_core_median"], res["words_reassigned_median"] = float(np.median(wl[core])), float(np.median(wl[~core]))

# --- silhouette on core sample -------------------------------------------------------
from sklearn.metrics import silhouette_score  # noqa: E402
rng = np.random.default_rng(42)
ci_core = np.flatnonzero(core)
pick = rng.choice(ci_core, size=min(6000, len(ci_core)), replace=False)
res["silhouette_core_cosine"] = float(silhouette_score(emb[pick], topic[pick], metric="cosine"))
pick_o = rng.choice(np.flatnonzero(~core), size=6000, replace=False)
res["silhouette_reassigned_cosine"] = float(silhouette_score(emb[pick_o], topic[pick_o], metric="cosine"))

json.dump(res, open(OUT / "topic_extra.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# --- UMAP 2-D (last, slow) --------------------------------------------------------------
import umap  # noqa: E402
p2 = OUT / "umap2d.npy"
if not p2.exists():
    xy = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.05, metric="cosine", random_state=42).fit_transform(emb)
    np.save(p2, xy)
print("done")
