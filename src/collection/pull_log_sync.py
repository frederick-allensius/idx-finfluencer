"""Sync the local pull log (data/logs/pull_log.csv) with the shared online tracker.

The tracker stores one document per person-month in collection `chunks`
(doc id `<person_id>_<YYYY-MM>`), each holding `items: {video_id: {...}}`, so
people editing different videos never overwrite each other (nested merge).

  export  -> writes data/logs/tracker_export/<doc_id>.json for seeding new rows
  import  -> reads a tracker dump (ArtifactData list with out_dir) and copies
             status / notes / updated_by / updated_at back into the CSV

Usage:
  python src/collection/pull_log_sync.py export
  python src/collection/pull_log_sync.py import <dump_dir>/chunks
"""
import json
import sys
from pathlib import Path

import pandas as pd

from yt_client import ROOT

LOG = ROOT / "data/logs/pull_log.csv"
EXPORT = ROOT / "data/logs/tracker_export"
STATIC = ["url", "title", "channel_title", "published_at", "duration_s",
          "content_kind", "name_in", "person_id", "person_name"]
SHARED = ["status", "notes", "updated_by", "updated_at"]


def export():
    log = pd.read_csv(LOG, dtype=str).fillna("")
    log["chunk"] = log.person_id + "_" + log.published_at.str[:7]
    EXPORT.mkdir(parents=True, exist_ok=True)
    for chunk, g in log.groupby("chunk"):
        items = {}
        for r in g.itertuples(index=False):
            it = {k: getattr(r, k) for k in STATIC}
            it["duration_s"] = int(it["duration_s"] or 0)
            it["status"] = r.status
            it["notes"] = r.notes
            items[r.video_id] = it
        (EXPORT / f"{chunk}.json").write_text(
            json.dumps({"person_id": g.person_id.iloc[0], "month": chunk[-7:], "items": items},
                       ensure_ascii=False), encoding="utf-8")
    print(f"{log.chunk.nunique()} chunk files -> {EXPORT.relative_to(ROOT)}")


def import_(dump_dir: str):
    log = pd.read_csv(LOG, dtype=str).fillna("")
    for c in SHARED:
        if c not in log:
            log[c] = ""
    updates = {}
    for f in Path(dump_dir).glob("*.json"):
        doc = json.loads(f.read_text(encoding="utf-8"))
        doc = doc.get("data", doc)
        for vid, it in doc.get("items", {}).items():
            updates[vid] = {c: str(it.get(c, "")) for c in SHARED}
    n = 0
    for i, vid in log.video_id.items():
        if vid in updates:
            for c, v in updates[vid].items():
                if v and log.at[i, c] != v:
                    log.at[i, c] = v
                    n += 1
    log.to_csv(LOG, index=False, encoding="utf-8")
    print(f"imported {n} field changes from {len(updates)} tracker rows")


def mark_pulled(by: str):
    """Set status from what is actually on disk: metadata in youtube_videos_raw.parquet
    plus a final transcript result (ok, or permanently none) => pulled."""
    log = pd.read_csv(LOG, dtype=str).fillna("")
    for c in SHARED:
        if c not in log:
            log[c] = ""
    meta = set(pd.read_parquet(ROOT / "data/raw/youtube_videos_raw.parquet", columns=["video_id"]).video_id)
    tr = pd.read_parquet(ROOT / "data/raw/youtube_transcripts.parquet").set_index("video_id")
    note = {"ok": "transcript ok", "no_transcript": "no transcript (title+description only)",
            "disabled": "captions disabled (title+description only)", "unavailable": "video unavailable"}
    now = pd.Timestamp.now(tz="UTC").isoformat()
    n = 0
    for i, vid in log.video_id.items():
        if vid in meta and vid in tr.index and tr.at[vid, "fetch_status"] in note:
            log.at[i, "status"] = "pulled"
            log.at[i, "notes"] = note[tr.at[vid, "fetch_status"]]
            log.at[i, "pulled_by"], log.at[i, "pulled_at"] = by, now
            n += 1
    log.to_csv(LOG, index=False, encoding="utf-8")
    print(f"marked {n}/{len(log)} pulled")




def apply_registry():
    """Set each video's status from data/raw/channel_registry.csv:
    excluded channel -> skipped; included channel, long-form -> to_pull (or keeps pulled);
    included channel, short (<=180s, a cut of its own episode) -> skipped; check -> to_review."""
    log = pd.read_csv(LOG, dtype=str).fillna("")
    reg = (pd.read_csv(ROOT / "data/raw/channel_registry.csv", dtype=str)
           .drop_duplicates("channel_title").set_index("channel_title"))  # a few clip channels share names
    for i, r in log.iterrows():
        title = r.channel_title.strip()
        dec, cat = (reg.at[title, "decision"], reg.at[title, "category"]) if title in reg.index else ("exclude", "unknown")
        long_ = int(r.duration_s or 0) > 180
        if dec == "exclude":
            status, note = "skipped", f"excluded channel ({cat})"
        elif dec == "check":
            status, note = "to_review", f"check channel is original ({cat})"
        elif not long_:
            status, note = "skipped", "short cut of the channel's own episode"
        elif r.status == "pulled":
            status, note = "pulled", r.notes or "transcript pulled"
        elif cat != "own" and r.name_in != "title":
            # on someone else's channel with the name only in the description: often a
            # different guest whose description merely mentions the person
            status, note = "to_review", "name only in description; confirm the person speaks"
        else:
            status, note = "to_pull", ""
        log.at[i, "status"], log.at[i, "notes"] = status, note
    # per-video human decisions (wrong guest, duplicate airing, needs checking) win over channel rules
    ov_path = ROOT / "data/raw/video_overrides.csv"
    if ov_path.exists():
        ov = pd.read_csv(ov_path, dtype=str).set_index("video_id")
        hit = log.video_id.isin(ov.index)
        log.loc[hit, "status"] = log.loc[hit, "video_id"].map(ov.status)
        log.loc[hit, "notes"] = log.loc[hit, "video_id"].map(ov.note)
    log.to_csv(LOG, index=False, encoding="utf-8")
    print(log.status.value_counts().to_string())


if __name__ == "__main__":
    if sys.argv[1] == "apply-registry":
        apply_registry()
        sys.exit()
    {"export": lambda: export(), "import": lambda: import_(sys.argv[2]),
     "mark-pulled": lambda: mark_pulled(sys.argv[2] if len(sys.argv) > 2 else "script")}[sys.argv[1]]()
