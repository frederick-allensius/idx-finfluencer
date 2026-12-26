"""Shared by 03_topics_full.py and 04_labelling_kit.py: every pulled transcript as one-minute segments (pandas only).

Kept apart from 03_topics_full.py because that script imports the heavy topic-model stack (torch, bertopic, hdbscan).
The video rules (dates, duration, sources, subscribers, duplicates, minimum videos per person) are in corpus_rules.py; here only
segments of at least MIN_WORDS words are kept.
"""
import importlib
import time

import pandas as pd

from common import ROOT

C2 = importlib.import_module("01_corpus")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_segments():
    """Segments of every video that passes corpus_rules.select_corpus() (the only gate into the study)."""
    from corpus_rules import select_corpus
    kept, _ = select_corpus()
    tr = kept.rename(columns={"channel": "channel"}).copy()
    n_short = 0
    rows, n_missing = [], 0
    for r in tr.itertuples():
        p = ROOT / r.transcript_path
        if not p.exists() or p.suffix != ".txt":
            n_missing += 1
            continue
        for b, v in C2.parse(p).items():
            if len(v.split()) >= C2.MIN_WORDS:
                rows.append(dict(video_id=r.video_id, influencer=r.influencer, channel=r.channel,
                                 channel_id=r.channel_id, published=r.published, seg_idx=b,
                                 start_s=b * C2.SEG_SECONDS, text=v))
    seg = pd.DataFrame(rows)
    log(f"videos {seg.video_id.nunique()} | segments {len(seg)} | short videos dropped {n_short} | missing files {n_missing}")
    return seg, n_short, n_missing
