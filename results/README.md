# results/

Outputs of the full run (all pulled transcripts, 26 topics). Each folder is named after the step that wrote it.

| Path | What it is |
|---|---|
| `topic_info.csv`, `topic_grid.csv`, `topic_model_comparison.csv`, `topic_reduction.csv`, `topic_stability*.csv`, `lda_topics.csv` | topic model, model selection, stability, LDA |
| `topic_share_by_influencer.csv`, `topic_share_by_quarter.csv` | topic shares |
| `labels/` | agreement between the two coders |
| `verification/` | LLM check of segment fit: shared inputs (items, topic cards, prompt, sample keys), one folder per rater (`deepseek/`, `gemma/`: answers, estimates, summary), `agreement/` with the humans |
| `baselines/` | K-means baseline |
| `topic_extra/` | similarity to topic centres, topic concentration over influencers (`11_topic_extra.py`) |
| `topic_shares/` | group shares over time, surge episodes, pooled versus equal weight (`10_topic_shares.py`) |
| `coverage/` | eligibility and coverage audit |
| `run_summary.json`, `timings_*.json` | run settings and time per step |
