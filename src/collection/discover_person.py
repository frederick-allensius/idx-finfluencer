"""Discover candidate videos featuring a tracked person (own channel + guest appearances).

Uses search.list (100 units/page), so it is for DISCOVERY only. Results are candidates:
every match must be verified before it enters video_appearances.

Usage: python src/collection/discover_person.py "<influencer name>" --pages 3
"""
import argparse
import json
import pandas as pd

from yt_client import ROOT, get, now_utc

OUT = ROOT / "data" / "raw" / "search"


def search_without_api_key(query: str, pages: int) -> list[dict]:
    """Discover public candidates only; dates and source eligibility need review."""
    from yt_dlp import YoutubeDL

    class StopOnBlockLogger:
        def debug(self, message):
            pass

        def warning(self, message):
            self._check(message)

        def error(self, message):
            self._check(message)
            print(message, flush=True)

        @staticmethod
        def _check(message):
            if any(s in message.lower() for s in (
                    "429", "too many requests", "not a bot", "confirm you're",
                    "confirm you’re", "ip blocked", "request blocked")):
                raise RuntimeError("IP_BLOCKED: stop collection; change network before resuming")

    with YoutubeDL(dict(extract_flat=True, skip_download=True, quiet=True,
                        retries=0, extractor_retries=0, socket_timeout=20,
                        logger=StopOnBlockLogger())) as ydl:
        result = ydl.extract_info(f"ytsearch{pages * 50}:{query}", download=False)
    items = []
    seen = set()
    for entry in result.get("entries", []):
        if not entry or entry.get("id") in seen:
            continue
        seen.add(entry["id"])
        items.append(dict(id={"videoId": entry["id"]}, snippet=dict(
            title=entry.get("title", ""), channelId=entry.get("channel_id", ""),
            channelTitle=entry.get("channel", ""), description=entry.get("description", ""),
            publishedAt=entry.get("upload_date")), duration_s=entry.get("duration"),
            url=entry.get("url"), channel_url=entry.get("channel_url")))
    return items


def search_videos(query: str, pages: int, published_after: str,
                  published_before: str | None = None) -> list[dict]:
    items, token = [], None
    for _ in range(pages):
        params = dict(part="snippet", q=f'"{query}"', type="video", maxResults=50,
                      publishedAfter=published_after, regionCode="ID",
                      relevanceLanguage="id", order="date")
        if published_before:
            params["publishedBefore"] = published_before
        if token:
            params["pageToken"] = token
        resp = get("search", **params)
        items += resp.get("items", [])
        token = resp.get("nextPageToken")
        if not token:
            break
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--pages", type=int, default=3)
    ap.add_argument("--after", default="2024-01-01T00:00:00Z")
    ap.add_argument("--before", default=None)
    ap.add_argument("--no-api-key", action="store_true",
                    help="Use public yt-dlp search; candidate dates must be verified separately")
    ap.add_argument("--monthly", action="store_true",
                    help="slice [after, before) into calendar months; search returns at most "
                         "a few hundred results per query, so slicing is needed for history")
    a = ap.parse_args()

    if a.no_api_key:
        if a.monthly:
            ap.error("--monthly uses the Data API; keyless search returns unfiltered candidates")
        OUT.mkdir(parents=True, exist_ok=True)
        items = search_without_api_key(a.query, a.pages)
        slug = a.query.lower().replace(" ", "_")
        path = OUT / f"search_{slug}_keyless_{now_utc()[:10]}.json"
        path.write_text(json.dumps(dict(query=a.query, retrieved_at=now_utc(),
                        backend="yt-dlp", dates_validated=False,
                        requested_after=a.after, requested_before=a.before,
                        items=items), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(items)} unique candidates -> {path.relative_to(ROOT)}; dates require review", flush=True)
        return

    if a.monthly:
        months = pd.date_range(a.after[:10], a.before[:10], freq="MS", tz="UTC")
        windows = [(s, e) for s, e in zip(months[:-1], months[1:])]
    else:
        windows = [(a.after, a.before)]

    OUT.mkdir(parents=True, exist_ok=True)
    slug = a.query.lower().replace(" ", "_")
    for start, end in windows:
        s = start if isinstance(start, str) else start.strftime("%Y-%m-%dT%H:%M:%SZ")
        e = end if (end is None or isinstance(end, str)) else end.strftime("%Y-%m-%dT%H:%M:%SZ")
        items = search_videos(a.query, a.pages, s, e)
        path = OUT / f"search_{slug}_{s[:10]}_{(e or 'now')[:10]}.json"
        path.write_text(json.dumps({"query": a.query, "retrieved_at": now_utc(),
                                    "published_after": s, "published_before": e,
                                    "items": items}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        print(f"{s[:10]}..{(e or 'now')[:10]}: {len(items)} results")


if __name__ == "__main__":
    main()
