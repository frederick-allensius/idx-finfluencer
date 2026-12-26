"""Minimal YouTube Data API v3 client with quota accounting.

The API key is read from the YOUTUBE_API_KEY environment variable (.env) and sent
as a header, never in the URL.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

BASE = "https://www.googleapis.com/youtube/v3"
QUOTA_COST = {"search": 100, "channels": 1, "playlistItems": 1, "videos": 1}
QUOTA_LOG = ROOT / "data" / "logs" / "quota_log.csv"


def _log_quota(endpoint: str, params: dict) -> None:
    QUOTA_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not QUOTA_LOG.exists()
    with QUOTA_LOG.open("a", encoding="utf-8") as f:
        if new:
            f.write("called_at_utc,endpoint,units,params\n")
        p = json.dumps({k: v for k, v in params.items() if k != "key"}, ensure_ascii=False)
        f.write(f'{datetime.now(timezone.utc).isoformat()},{endpoint},{QUOTA_COST[endpoint]},"{p.replace(chr(34), chr(39))}"\n')


def get(endpoint: str, **params) -> dict:
    key = os.environ["YOUTUBE_API_KEY"]
    for attempt in range(4):
        r = requests.get(f"{BASE}/{endpoint}", params=params,
                         headers={"X-Goog-Api-Key": key}, timeout=30)
        _log_quota(endpoint, params)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (500, 503):
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"{endpoint} {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"{endpoint} failed after retries")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()
