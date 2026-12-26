"""The single place where the corpus rules live: tracker -> list of videos that enter the study.

Everything downstream (segments, topic model, labels, index) must start from `select_corpus()`.
`python src/analysis/corpus_rules.py` writes the result and an audit, and stops with an error if a rule is broken.

Rules (applied in this order; every excluded video gets exactly one reason, the first rule it fails):
  1. status `pulled` in tracker.csv and the transcript file exists
  2. person is not on EXCLUDED_PERSONS
  3. published within WINDOW
  4. duration > MIN_DURATION_S seconds (metadata from the YouTube API)
  5. uploading channel is in channel_registry.csv with decision `include` and category in SOURCE_CATEGORIES
  6. uploading channel has at least MIN_SUBSCRIBERS subscribers
  7. one video belongs to one person (the first row in the tracker that passes rules 1-6 wins)
  8. near-duplicate / cut: more than DUP_SHARE of its 8-word shingles already appear in a longer kept video
  9. the person keeps at least MIN_VIDEOS videos after rules 1-8
Segments of fewer than MIN_WORDS words are dropped later, in segments_lib.build_segments.
"""
import collections
import json
import zlib

import pandas as pd

from common import ROOT

WINDOW = ("2024-01-01", "2026-10-25")
MIN_DURATION_S = 180
MIN_SUBSCRIBERS = 10_000
SOURCE_CATEGORIES = {"own", "podcast", "brokerage", "media"}   # no clippers, events, organisations' own pages
MIN_VIDEOS = 10
DUP_SHARE = 0.5
SHINGLE = 8
EXCLUDED_PERSONS = {   # dropped by the team on 2026-12-25 (fewer than ten usable videos or off-topic)
    "P20", "P27", "P22", "P24", "P25",
    "P19", "P26", "P21", "P23",
}
OUT = ROOT / "data/intermediate"


def _transcript_words(path):
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    return " ".join(l.split("] ", 1)[1] for l in lines if l.startswith("[") and "] " in l).lower().split()


def _shingles(words):
    return {h for h in (zlib.crc32(" ".join(words[i:i + SHINGLE]).encode()) for i in range(len(words) - SHINGLE + 1))
            if h % 4 == 0}     # a fixed quarter of the hashes is enough to see shared text


def select_corpus():
    """Return (kept, excluded): two DataFrames. `excluded` has the single reason for each dropped tracker row."""
    tr = pd.read_csv(ROOT / "tracker.csv", dtype=str).fillna("")
    tr["video_id"] = tr.video_link.str.extract(r"v=([A-Za-z0-9_-]{11})")
    tr["published"] = pd.to_datetime(tr.published, errors="coerce")
    meta = pd.read_parquet(ROOT / "data/raw/youtube_videos_raw.parquet",
                           columns=["video_id", "channel_id", "duration_s", "subscriber_count"]).drop_duplicates("video_id")
    reg = pd.read_csv(ROOT / "data/raw/channel_registry.csv")[["channel_id", "category", "decision"]]
    tr = tr.merge(meta, on="video_id", how="left").merge(reg, on="channel_id", how="left")
    tr["file_ok"] = tr.transcript_path.map(lambda p: bool(p) and (ROOT / p).exists())

    reason = pd.Series("", index=tr.index)

    def fail(mask, text):
        nonlocal reason
        reason = reason.mask((reason == "") & mask, text)

    fail(tr.status != "pulled", "1 not pulled")
    fail(tr.video_id.isna() | ~tr.file_ok, "1 no transcript file")
    fail(tr.influencer.isin(EXCLUDED_PERSONS), "2 person dropped")
    fail(~tr.published.between(*WINDOW), "3 outside date window")
    fail(~(tr.duration_s > MIN_DURATION_S), "4 duration <= 3 min or unknown")
    fail(tr.decision.ne("include") | ~tr.category.isin(SOURCE_CATEGORIES), "5 source not allowed")
    fail(~(tr.subscriber_count >= MIN_SUBSCRIBERS), "6 channel under 10k subscribers")
    passing = tr.video_id.where(reason == "")        # only rows that passed rules 1-6 compete for a shared video
    fail(passing.notna() & passing.duplicated(keep="first"), "7 same video under another person")

    cand = tr[reason == ""].sort_values("duration_s", ascending=False)
    index, dup = collections.defaultdict(list), {}
    for r in cand.itertuples():
        s = _shingles(_transcript_words(r.transcript_path))
        hits = collections.Counter(k for h in s for k in index.get(h, ()))
        if s and hits and max(hits.values()) / len(s) > DUP_SHARE:
            dup[r.Index] = "8 near-duplicate or cut of a longer video"
            continue
        for h in s:
            index[h].append(r.video_id)
    for i, text in dup.items():
        reason[i] = text

    n = tr[reason == ""].groupby("influencer").size()
    small = set(n[n < MIN_VIDEOS].index)
    fail(tr.influencer.isin(small) & (reason == ""), f"9 person under {MIN_VIDEOS} videos")
    tr["reason"] = reason
    keep_cols = ["video_id", "influencer", "published", "channel", "channel_id", "duration_s", "subscriber_count",
                 "category", "transcript_path"]
    kept = tr[tr.reason == ""][keep_cols].reset_index(drop=True)
    excluded = tr[tr.reason != ""][["video_id", "influencer", "published", "channel", "status", "reason"]]
    return kept, excluded


def check(kept):
    """Fail loudly if the kept set breaks a rule or is badly unbalanced over time."""
    assert kept.video_id.is_unique, "a video appears twice"
    assert kept.published.between(*WINDOW).all(), "date window broken"
    assert (kept.duration_s > MIN_DURATION_S).all(), "duration rule broken"
    assert (kept.subscriber_count >= MIN_SUBSCRIBERS).all(), "subscriber rule broken"
    assert kept.category.isin(SOURCE_CATEGORIES).all(), "source rule broken"
    assert not set(kept.influencer) & EXCLUDED_PERSONS, "dropped person present"
    assert (kept.groupby("influencer").size() >= MIN_VIDEOS).all(), "a person has too few videos"
    months = kept.published.dt.to_period("M").value_counts()
    full = pd.period_range(WINDOW[0][:7], "2026-09", freq="M")
    assert all(months.get(m, 0) >= 20 for m in full), "a month has fewer than 20 videos"


def audit(kept, excluded):
    k = kept.assign(h=kept.duration_s / 3600, m=kept.published.dt.to_period("M"))
    monthly = k.groupby("m").agg(videos=("video_id", "count"), hours=("h", "sum"), persons=("influencer", "nunique"))
    return {
        "rules": dict(window=WINDOW, min_duration_s=MIN_DURATION_S, min_subscribers=MIN_SUBSCRIBERS,
                      source_categories=sorted(SOURCE_CATEGORIES), min_videos=MIN_VIDEOS, dup_share=DUP_SHARE),
        "videos": len(kept), "persons": kept.influencer.nunique(),
        "videos_per_person": kept.groupby("influencer").size().sort_values(ascending=False).to_dict(),
        "excluded_by_reason": excluded.reason.value_counts().sort_index().to_dict(),
        "monthly_videos_min_max": [int(monthly.videos.min()), int(monthly.videos.max())],
        "monthly_hours_min_max": [round(float(monthly.hours.min()), 1), round(float(monthly.hours.max()), 1)],
        "monthly": {str(m): dict(videos=int(r.videos), hours=round(float(r.hours), 1), persons=int(r.persons))
                    for m, r in monthly.iterrows()},
    }


def main():
    kept, excluded = select_corpus()
    check(kept)
    OUT.mkdir(parents=True, exist_ok=True)
    kept.to_csv(OUT / "corpus_videos.csv", index=False)
    excluded.to_csv(OUT / "corpus_exclusions.csv", index=False)
    a = audit(kept, excluded)
    (OUT / "corpus_audit.json").write_text(json.dumps(a, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"{a['videos']} videos, {a['persons']} persons; all rules hold")
    print(json.dumps({k: a[k] for k in ("videos_per_person", "excluded_by_reason", "monthly_videos_min_max")}, indent=1))


if __name__ == "__main__":
    main()
