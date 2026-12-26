"""Fetch transcripts for every video in youtube_videos_raw.parquet (resumable).

Each video's result is cached as data/raw/transcripts/<video_id>.json, so re-running
only fetches what is missing or previously failed for a transient reason. Then all
cache files are compiled into data/raw/youtube_transcripts.parquet.

Prefers Indonesian (manual, then auto-generated), falls back to English.
Usage: python src/collection/youtube_transcripts.py [--sleep 1.5]
"""
import argparse
import json
import random
import time

import pandas as pd
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (NoTranscriptFound, TranscriptsDisabled,
                                            VideoUnavailable)

from yt_client import ROOT, now_utc

VIDEOS = ROOT / "data/raw/youtube_videos_raw.parquet"
CACHE = ROOT / "data/raw/transcripts"
OUT = ROOT / "data/raw/youtube_transcripts.parquet"
PERMANENT = {"no_transcript", "disabled", "unavailable"}


def is_ip_blocked(result: dict) -> bool:
    """A blocked request must stop the batch without trying another video."""
    error = result.get("error", "").lower()
    return result.get("status") == "error" and any(marker in error for marker in (
        "ipblocked", "requestblocked", "too many requests", "http error 429",
        "sign in to confirm", "not a bot",
    ))


def fetch_one(api: YouTubeTranscriptApi, vid: str) -> dict:
    base = dict(video_id=vid, retrieved_at=now_utc())
    try:
        tl = api.list(vid)
        try:
            t = tl.find_manually_created_transcript(["id"])
        except NoTranscriptFound:
            try:
                t = tl.find_generated_transcript(["id"])
            except NoTranscriptFound:
                t = tl.find_transcript(["id", "en"])
        snippets = t.fetch()
        return {**base, "status": "ok", "transcript_language": t.language_code,
                "transcript_source": "auto" if t.is_generated else "manual",
                "segments": [{"start": s.start, "dur": s.duration, "text": s.text} for s in snippets]}
    except TranscriptsDisabled:
        return {**base, "status": "disabled"}
    except NoTranscriptFound:
        return {**base, "status": "no_transcript"}
    except VideoUnavailable:
        return {**base, "status": "unavailable"}
    except Exception as e:  # rate limit / IP block / network: retry on next run
        return {**base, "status": "error", "error": f"{type(e).__name__}: {str(e)[:200]}"}


def balance_queue(ids, person_of, pulled, cap):
    """Reorder `ids` (longest first) so that no one person dominates the batch.

    Round-robin over people, starting with the person who has the fewest transcripts so far, taking each person's
    longest remaining video per round, and never letting a person go above `cap` transcripts (already pulled + this batch).
    cap <= 0 keeps the old behaviour (longest first, no cap)."""
    if cap <= 0:
        return list(ids)
    by_person = {}
    for vid in ids:
        by_person.setdefault(person_of.get(vid, ""), []).append(vid)
    taken = {p: 0 for p in by_person}
    out = []
    while True:
        progressed = False
        for p in sorted(by_person, key=lambda q: (pulled.get(q, 0) + taken[q], q)):
            if by_person[p] and pulled.get(p, 0) + taken[p] < cap:
                out.append(by_person[p].pop(0)); taken[p] += 1; progressed = True
        if not progressed:
            return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=1.5)
    ap.add_argument("--person-id", help="Restrict requests to one person in the pull log")
    ap.add_argument("--video-id", action="append", help="Only request explicitly reviewed video IDs; repeatable")
    ap.add_argument("--min-duration", type=float, default=0,
                    help="Only request videos strictly longer than this many seconds")
    ap.add_argument("--max-per-person", type=int, default=150,
                    help="Round-robin the queue over people and stop adding videos for a person once they have this many "
                         "transcripts (pulled + this batch); 0 turns the balancing off")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    # only videos the pull log marks as wanted (registry-approved channels, long-form);
    # longest first: full podcast appearances matter more than segments
    log = pd.read_csv(ROOT / "data/logs/pull_log.csv", dtype=str).fillna("")
    wanted = set(log.video_id[log.status.isin(["to_pull", "claimed", "pulled", "failed"])])
    selected = log[log.video_id.isin(wanted)]
    if a.person_id:
        selected = selected[selected.person_id == a.person_id]
    if a.video_id:
        selected = selected[selected.video_id.isin(a.video_id)]
    selected_ids = set(selected.video_id)
    vids = pd.read_parquet(VIDEOS, columns=["video_id", "duration_s"])
    # transcripts already saved as TXT, with either ID or date_ID filenames
    existing_txt = {p.stem[-11:] for p in (ROOT / "transcripts").glob("*/*.txt")}
    ids = vids[vids.video_id.isin(wanted)] \
        .sort_values("duration_s", ascending=False).video_id.tolist()
    compile_ids = list(dict.fromkeys(ids))
    eligible = set(vids.loc[vids.duration_s > a.min_duration, "video_id"])
    ids = [vid for vid in compile_ids if vid in selected_ids and vid in eligible
           and vid not in existing_txt]

    if a.max_per_person > 0:
        person_of = dict(zip(log.video_id, log.person_id))
        done = set(log.video_id[log.status == "pulled"]) | existing_txt
        pulled = {}
        for vid in done:
            if vid in person_of:
                pulled[person_of[vid]] = pulled.get(person_of[vid], 0) + 1
        before = len(ids)
        ids = balance_queue(ids, person_of, pulled, a.max_per_person)
        print(f"balanced queue: {before} -> {len(ids)} videos (max {a.max_per_person} transcripts per person)")

    todo = []
    for vid in ids:
        f = CACHE / f"{vid}.json"
        if not f.exists() or json.loads(f.read_text(encoding="utf-8"))["status"] not in PERMANENT | {"ok"}:
            todo.append(vid)
    print(f"{len(ids)} videos, {len(todo)} to fetch")

    api = YouTubeTranscriptApi()
    consecutive_errors = 0
    blocked = False
    for i, vid in enumerate(todo, 1):
        r = fetch_one(api, vid)
        (CACHE / f"{vid}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        if is_ip_blocked(r):
            print(f"[{i}/{len(todo)}] {vid}: IP blocked; stopped immediately. "
                  "Change network before resuming.", flush=True)
            blocked = True
            break
        consecutive_errors = consecutive_errors + 1 if r["status"] == "error" else 0
        if i % 25 == 0 or r["status"] == "error":
            print(f"[{i}/{len(todo)}] {vid} {r['status']} {r.get('error', '')}", flush=True)
        if consecutive_errors >= 5:
            print("5 errors in a row (likely rate-limited) - stopping; re-run later to resume.")
            break
        time.sleep(a.sleep + random.random())

    rows = []
    # A restricted batch must not discard earlier rows from the compiled dataset.
    for vid in compile_ids:
        f = CACHE / f"{vid}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append(dict(
            video_id=vid,
            transcript=" ".join(s["text"] for s in r.get("segments", [])),
            transcript_language=r.get("transcript_language", ""),
            transcript_available=r["status"] == "ok",
            transcript_source=r.get("transcript_source", ""),
            fetch_status=r["status"], retrieved_at=r["retrieved_at"]))
    df = pd.DataFrame(rows)
    if df.empty:
        print("No cached results to compile; existing parquet preserved.")
        if blocked:
            raise SystemExit(3)
        return
    # keep compiled rows that fall outside this run's selection (e.g. now covered by a collaborator file)
    if OUT.exists():
        old = pd.read_parquet(OUT)
        df = pd.concat([df, old[~old.video_id.isin(df.video_id)]], ignore_index=True)
    df.to_parquet(OUT, index=False)
    print(f"-> {OUT.relative_to(ROOT)}")
    print(df.fetch_status.value_counts().to_string())
    if blocked:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
