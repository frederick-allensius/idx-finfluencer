"""Fetch full metadata for every video in the pull log -> data/raw/youtube_videos_raw.parquet.

Raw API responses are also kept as JSON (data/raw/videos_api/) so the parquet can be rebuilt.
Usage: python src/collection/youtube_videos.py
"""
import json

import pandas as pd

from build_candidates import iso_dur
from yt_client import ROOT, get, now_utc

LOG = ROOT / "data/logs/pull_log.csv"
OUT = ROOT / "data/raw/youtube_videos_raw.parquet"
API_DIR = ROOT / "data/raw/videos_api"


def main():
    log = pd.read_csv(LOG, dtype=str).fillna("")
    ids = log.video_id.unique().tolist()
    retrieved = now_utc()
    API_DIR.mkdir(parents=True, exist_ok=True)

    videos = []
    for k in range(0, len(ids), 50):
        resp = get("videos", part="snippet,contentDetails,statistics", id=",".join(ids[k:k + 50]))
        (API_DIR / f"videos_{retrieved[:10]}_{k // 50:03d}.json").write_text(
            json.dumps(resp, ensure_ascii=False), encoding="utf-8")
        videos += resp["items"]

    ch_ids = list({v["snippet"]["channelId"] for v in videos})
    subs = {}
    for k in range(0, len(ch_ids), 50):
        for c in get("channels", part="statistics", id=",".join(ch_ids[k:k + 50]))["items"]:
            subs[c["id"]] = int(c["statistics"].get("subscriberCount", 0) or 0)

    person = log.drop_duplicates("video_id").set_index("video_id")
    rows = []
    for v in videos:
        sn, st = v["snippet"], v.get("statistics", {})
        rows.append(dict(
            video_id=v["id"], channel_id=sn["channelId"], channel_title=sn["channelTitle"],
            person_id=person.at[v["id"], "person_id"],
            published_at=pd.Timestamp(sn["publishedAt"]),
            title=sn["title"], description=sn.get("description", ""),
            tags="|".join(sn.get("tags", [])),
            default_audio_language=sn.get("defaultAudioLanguage", ""),
            view_count=int(st.get("viewCount", 0) or 0),
            like_count=int(st.get("likeCount", 0) or 0),
            comment_count=int(st.get("commentCount", 0) or 0),
            duration=v["contentDetails"].get("duration", ""),
            duration_s=iso_dur(v["contentDetails"].get("duration")),
            subscriber_count=subs.get(sn["channelId"]),
            retrieved_at=retrieved,
        ))
    df = pd.DataFrame(rows)
    missing = set(ids) - set(df.video_id)
    df.to_parquet(OUT, index=False)
    print(f"{len(df)} videos -> {OUT.relative_to(ROOT)}; {len(missing)} unavailable (deleted/private)")
    if missing:
        (ROOT / "data/logs/videos_unavailable.txt").write_text("\n".join(sorted(missing)))


if __name__ == "__main__":
    main()
