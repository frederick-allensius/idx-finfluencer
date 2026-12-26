"""Merge search results for a person into a deduplicated candidate list, enrich with
videos.list (duration, stats, full description), and seed/refresh the pull log.

Usage: python src/collection/build_candidates.py "<influencer name>" P001
"""
import argparse
import glob
import json
import re

import pandas as pd

from yt_client import ROOT, get, now_utc

LOG = ROOT / "data" / "logs" / "pull_log.csv"
LOG_COLS = ["video_id", "url", "person_id", "person_name", "channel_id", "channel_title",
            "published_at", "title", "duration_s", "content_kind", "name_in",
            "status", "assigned_to", "pulled_by", "pulled_at", "notes", "added_at"]


def iso_dur(s: str) -> int:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return 0
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


def content_kind(row) -> str:
    t = f"{row.title} {row.channel_title}".lower()
    if row.duration_s <= 180 or "#short" in t:
        return "short"
    if "clip" in row.channel_title.lower():
        return "clip_channel"
    return "long"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("person_id")
    a = ap.parse_args()
    slug = a.name.lower().replace(" ", "_")

    items = []
    for f in sorted(glob.glob(str(ROOT / "data/raw/search" / f"search_{slug}_*.json"))):
        items += json.load(open(f, encoding="utf-8"))["items"]
    ids = list(dict.fromkeys(i["id"]["videoId"] for i in items))
    print(f"{len(items)} search hits -> {len(ids)} unique videos")

    rows = []
    for k in range(0, len(ids), 50):
        resp = get("videos", part="snippet,contentDetails,statistics", id=",".join(ids[k:k + 50]))
        for v in resp["items"]:
            sn = v["snippet"]
            rows.append(dict(
                video_id=v["id"], url=f"https://www.youtube.com/watch?v={v['id']}",
                channel_id=sn["channelId"], channel_title=sn["channelTitle"],
                published_at=sn["publishedAt"], title=sn["title"],
                description=sn.get("description", ""),
                duration_s=iso_dur(v["contentDetails"].get("duration")),
                view_count=int(v["statistics"].get("viewCount", 0)),
            ))
    df = pd.DataFrame(rows)
    pat = re.compile(re.escape(a.name).replace(r"\ ", r"\s*"), re.I)
    df["name_in"] = df.apply(lambda r: "title" if pat.search(r.title) else
                             ("description" if pat.search(r.description) else "neither"), axis=1)
    df["content_kind"] = df.apply(content_kind, axis=1)
    df["person_id"], df["person_name"] = a.person_id, a.name
    df["retrieved_at"] = now_utc()

    out = ROOT / "data/intermediate" / f"candidates_{slug}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"candidates -> {out.relative_to(ROOT)}")
    print(df.content_kind.value_counts().to_string())

    # Seed pull log: new rows only; never overwrite status/notes a human already set.
    log = pd.read_csv(LOG, dtype=str) if LOG.exists() else pd.DataFrame(columns=LOG_COLS)
    new = df[~df.video_id.isin(log.video_id)].copy()
    new["status"] = "to_review"
    new["added_at"] = now_utc()
    for c in LOG_COLS:
        if c not in new:
            new[c] = ""
    log = pd.concat([log, new[LOG_COLS].astype(str)], ignore_index=True)
    log.sort_values("published_at").to_csv(LOG, index=False, encoding="utf-8")
    print(f"pull log: +{len(new)} rows, {len(log)} total -> {LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
