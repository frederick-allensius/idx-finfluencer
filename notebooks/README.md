# Notebooks (Pipeline from Raw Data to Topics)

Run the notebooks in this order. Each notebook reads the output of the one before it.

| Notebook | What it does | Time (all switches off) |
|---|---|---|
| `01_collect.ipynb` | Metadata and transcripts from YouTube | seconds |
| `02_corpus_segments.ipynb` | Nine corpus rules, then one-minute segments | about 1 minute |
| `03_embeddings_topics.ipynb` | Embeddings, BERTopic, LDA, K-means, topic of every segment | seconds |

## Switches

Each slow step has a switch at the top of the notebook. All switches are `False`. A `False` switch loads the saved file and shows its result. A `True` switch computes the step again.

| Switch | Notebook | Time when `True` | Needs |
|---|---|---|---|
| `SEARCH` | 01 | seconds | `YOUTUBE_API_KEY` in `.env` (100 quota units per search) |
| `PULL_METADATA` | 01 | seconds | `YOUTUBE_API_KEY` in `.env` |
| `PULL_TRANSCRIPTS` | 01 | 1 to 3 seconds per video | internet, no IP block |
| `EMBED` | 03 | about 7 minutes | GPU (a CPU takes hours) |
| `FIT_TOPICS` | 03 | about 25 minutes, plus about 30 minutes for K-means | `EMBED` file or GPU |

## What code cannot recreate

Two files hold decisions that people made:
- `tracker.csv` lists every candidate video and its status.
- `data/raw/channel_registry.csv` lists the channels and their category.

A new pull gives the same raw videos. The choice of which videos count as candidates comes from these two files.

## Setup

1. Install the packages: `pip install -r requirements.txt jupyter`.
2. Put `YOUTUBE_API_KEY=...` in a `.env` file in the repository root. Never commit this file.
3. Start Jupyter in the repository root or in `notebooks/`. The notebooks find the root by themselves.

## Reproducibility

- Every notebook sets `SEED = 42`. UMAP uses the seeds 42 and 7. K-means uses the seeds 42, 7 and 123.
- The topic model runs on a GPU. A run on other hardware can differ in the last decimals, even with the same seeds.
- Notebook 02 checks that its video list and its segments match the saved files. The check prints `True` when they match.
- Each notebook writes its step times to `results/timings_<name>.json`.

## Later notebooks

The topic labels of the two coders and the language-model check of the segments come after these three. They need spreadsheets that people fill in. See `human_tasks/README.md`.
