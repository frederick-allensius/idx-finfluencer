"""List EVERY upload of each approved channel (cheap: 1 unit per 50 videos) and match
person aliases in title/description. Finds appearances that search.list missed.

Very large media channels (> MAX_UPLOADS videos) are skipped here; they are covered by
channel-restricted search instead.

Usage: python src/collection/scan_host_channels.py P001 "<influencer name>" --alias hengky hengki henky
Output: data/raw/channel_uploads/<channel_id>.parquet (all uploads, cached per channel)
        data/intermediate/scan_matches_<person_id>.parquet (matched, not yet in the pull log)
"""
import argparse
import re

import pandas as pd

from yt_client import ROOT, get, now_utc

UPLOADS = ROOT / "data/raw/channel_uploads"
MAX_UPLOADS = 8000


def list_uploads(channel_id: str) -> pd.DataFrame:
    out = UPLOADS / f"{channel_id}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    ch = get("channels", part="contentDetails,statistics", id=channel_id)["items"][0]
    n = int(ch["statistics"].get("videoCount", 0))
    if n > MAX_UPLOADS:
        print(f"  skip {channel_id}: {n} uploads (use channel-restricted search)")
        return pd.DataFrame()
    pl = ch["contentDetails"]["relatedPlaylists"]["uploads"]
    rows, token = [], None
    while True:
        params = dict(part="snippet", playlistId=pl, maxResults=50)
        if token:
            params["pageToken"] = token
        resp = get("playlistItems", **params)
        for it in resp["items"]:
            sn = it["snippet"]
            rows.append(dict(video_id=sn["resourceId"]["videoId"], channel_id=channel_id,
                             channel_title=sn.get("channelTitle", ""), published_at=sn["publishedAt"],
                             title=sn["title"], description=sn.get("description", "")))
        token = resp.get("nextPageToken")
        if not token:
            break
    df = pd.DataFrame(rows)
    df["retrieved_at"] = now_utc()
    UPLOADS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("person_id")
    ap.add_argument("name")
    ap.add_argument("--alias", nargs="*", default=[])
    ap.add_argument("--after", default="2024-01-01")
    a = ap.parse_args()

    reg = pd.read_csv(ROOT / "data/raw/channel_registry.csv", dtype=str)
    inc = reg[reg.decision == "include"]
    pat = re.compile("|".join([re.escape(a.name)] + [rf"\b{re.escape(x)}\b" for x in a.alias]), re.I)

    allm = []
    for r in inc.itertuples():
        df = list_uploads(r.channel_id)
        print(f"{r.channel_title}: {len(df)} uploads")
        if df.empty:
            continue
        df = df[df.published_at >= a.after]
        m = df[df.title.str.contains(pat) | df.description.str.contains(pat)].copy()
        m["match_in"] = m.title.str.contains(pat).map({True: "title", False: "description"})
        allm.append(m)
    m = pd.concat(allm, ignore_index=True)

    log = pd.read_csv(ROOT / "data/logs/pull_log.csv", dtype=str)
    m.to_parquet(ROOT / f"data/intermediate/scan_all_{a.person_id}.parquet", index=False)  # incl. already-logged
    new = m[~m.video_id.isin(log.video_id)].copy()
    new["person_id"], new["person_name"] = a.person_id, a.name
    out = ROOT / f"data/intermediate/scan_matches_{a.person_id}.parquet"
    new.to_parquet(out, index=False)
    print(f"{len(m)} matches, {len(new)} not yet in pull log -> {out.relative_to(ROOT)}")
    print(new.groupby(["channel_title", "match_in"]).size().to_string())


if __name__ == "__main__":
    main()
