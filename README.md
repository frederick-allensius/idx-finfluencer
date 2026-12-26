# Topic modelling of Indonesian financial-influencer discourse on YouTube

Code, data and results for the paper on the spoken content of Indonesian financial influencers on YouTube.
1,566 videos of 16 influencers (coded P1 to P16) are cut into one-minute segments (63,813), embedded with an Indonesian
sentence encoder and clustered with BERTopic (26 topics).

```
transcripts/        one text file per video, in one folder per influencer code (P1, P2, ...)
tracker.csv         one row per video: influencer code, status, channel, title, link, transcript path
data/raw/           channel registry, per-video overrides, video metadata, IDX trading days (dates only)
data/logs/          pull log and quota logs
data/intermediate/  segments, segment topics, corpus audit (the embeddings are rebuilt by 03_topics_full.py)
src/collection/     find videos, decide which channels count, pull transcripts
src/analysis/       numbered scripts 01 to 11, see src/analysis/README.md
notebooks/          01_collect, 02_corpus_segments, 03_embeddings_topics: the pipeline step by step
human_tasks/        the two coders' topic labels and the two verifiers' segment checks
llm_run/            the package that ran the two language-model raters (DeepSeek, Gemma) and their answers
results/            outputs of the full run, see results/README.md
```

Setup: `pip install -r requirements.txt` (an NVIDIA GPU is needed for `03_topics_full.py`).
Collection needs a YouTube Data API key in `.env` (copy `.env.example`); the LLM check needs `OPENROUTER_API_KEY`.

Each video is listed by its public YouTube link in `tracker.csv`. Influencers are coded (P1, P2, ...) in the repository and in the results.
Segments are one minute long (`SEG_SECONDS = 60` in `src/analysis/segments_lib.py`).
