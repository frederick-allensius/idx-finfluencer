# src/analysis

Scripts run in numbered order. Support modules (`common.py`, `corpus_rules.py`, `segments_lib.py`, `run_lib.py`, `verify_lib.py`) are imported, not run.

| # | Script | What it does |
|---|---|---|
| 01 | `01_corpus.py` | reads `tracker.csv` and the transcripts, applies the corpus rules, makes one-minute segments |
| 02 | `02_topics.py` | BERTopic building blocks (embedding, UMAP, HDBSCAN, c-TF-IDF), imported by 03 and 08 |
| 03 | `03_topics_full.py` | the topic model: grid over `min_cluster_size`, seed stability, topic reduction, LDA baseline, coding sheets (needs a GPU) |
| 04 | `04_labelling_kit.py` | builds the sheets the coders and verifiers fill in |
| 05 | `05_label_agreement.py` | Cohen's kappa between the coders, and between the humans and the LLM |
| 06 | `06_coverage_audit.py` | which influencers are eligible, coverage by week and quarter |
| 07 | `07_llm_verify.py` | an LLM checks a stratified sample of segments: does the segment fit its topic? |
| 08 | `08_baselines.py` | K-means baseline on the same embeddings |
| 09 | `09_extend_human_sample.py` | extends the human sample so both language models answered every human row |
| 10 | `10_topic_shares.py` | share of each topic group over time (pooled and equal weight), surge episodes, topic mix per influencer |
| 11 | `11_topic_extra.py` | similarity between topic centres, silhouette, fit by similarity, concentration of each topic on influencers |

Order: `03`, then `04` and the coders label (`human_tasks/topic_labels/`), `05 topics`, `07 prepare`, `04 --only verify`, `07 run`, the verifiers fill their sheets, `05 verify`, then `06`, `08`, `09`, `10`, `11`.
`11_topic_extra.py` needs `data/intermediate/segment_embeddings.npy`, which `03_topics_full.py` writes (it is not stored in the repository).
Collection scripts are in `src/collection/`.
