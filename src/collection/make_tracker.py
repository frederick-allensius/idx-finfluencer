"""Build the single shared tracker (tracker.csv at the repo root) and write each pulled
transcript as readable text under transcripts/<influencer>/<date>_<video_id>.txt.

tracker.csv lists every video that is (or may be) part of the dataset - pulled, to pull,
or to review. Skipped videos (clips, other guests, duplicates) stay in data/logs/pull_log.csv
with their reason, but are left out here.

Usage: python src/collection/make_tracker.py
"""
import json
import re

import pandas as pd

from yt_client import ROOT

LOG = ROOT / "data/logs/pull_log.csv"
CACHE = ROOT / "data/raw/transcripts"
TXT = ROOT / "transcripts"
OUT = ROOT / "tracker.csv"
KEEP = ["pulled", "to_pull", "claimed", "to_review", "failed"]


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    log = pd.read_csv(LOG, dtype=str).fillna("")
    on_disk = {p.stem[-11:]: p for p in (ROOT / "transcripts").glob("*/*.txt")}   # transcripts already saved (<id>.txt or <date>_<id>.txt)
    log = log[log.status.isin(KEEP) | log.video_id.isin(on_disk)].sort_values(["person_name", "published_at"])

    rows = []
    for r in log.itertuples():
        path = ""
        f = CACHE / f"{r.video_id}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            if d["status"] == "ok":
                p = TXT / slug(r.person_name) / f"{r.published_at[:10]}_{r.video_id}.txt"
                p.parent.mkdir(parents=True, exist_ok=True)
                header = (f"# {r.title}\n# {r.url}\n# channel: {r.channel_title} | published: {r.published_at}"
                          f" | influencer: {r.person_name}\n# transcript: {d.get('transcript_source')}"
                          f" ({d.get('transcript_language')}), retrieved {d['retrieved_at'][:10]}\n\n")
                text = "\n".join(f"[{int(s['start']) // 60:02d}:{int(s['start']) % 60:02d}] {s['text']}"
                                 for s in d["segments"])
                p.write_text(header + text + "\n", encoding="utf-8")
                path = p.relative_to(ROOT).as_posix()
        if not path and r.video_id in on_disk:
            path = on_disk[r.video_id].relative_to(ROOT).as_posix()
        rows.append(dict(influencer=r.person_name, status=r.status, published=r.published_at[:10],
                         channel=r.channel_title, video_title=r.title, video_link=r.url,
                         transcript_path=path,
                         also_features=getattr(r, "co_influencers", ""), notes=r.notes))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"tracker.csv: {len(df)} videos ({(df.transcript_path != '').sum()} with transcript)")
    print(df.groupby(["influencer", "status"]).size().to_string())


if __name__ == "__main__":
    main()
