"""Build the files the humans fill in (human_tasks/topic_labels and topic_verification) from the full topic-model run.

Needs the output of 03_topics_full.py (results/coding_sheet_coder_*.csv, topic_info.csv).
  Task 1  coder_A.csv / coder_B.csv    one row per topic: keywords, share and six random segments; fill `label` (+ `notes`).
          The two coders get the same topics in a different random order, so neither anchors on the other's order.
  Task 4  (--only verify) verifier_A.csv / verifier_B.csv in human_tasks/topic_verification/:
          a simple random sample of 200 rows (seed 42) of the topic model, split 100/100 (optionally --overlap rows shared);
          fill `fits` (ya/tidak) blind to the LLM's answers. Needs `07_llm_verify.py prepare` first (same rows, same topic cards).

Existing files are never overwritten (people may already be working in them); use --force only before anybody starts.
Usage: python src/analysis/04_labelling_kit.py [--only topics|verify] [--force]
"""
import argparse

import numpy as np
import pandas as pd

from common import ROOT

HT = ROOT / "human_tasks"
RES = ROOT / "results"
T1 = HT / "topic_labels"

def write_new(path, df, force, **kw):
    if path.exists() and not force:
        print(f"keep existing {path.relative_to(ROOT)} (use --force to rebuild)")
        return False
    df.to_csv(path, index=False, encoding="utf-8-sig", **kw)
    print(f"wrote {path.relative_to(ROOT)} ({len(df)} rows)")
    return True


def verify_sheets(run_name, n, overlap, force, who=("Moses", "Frederick")):
    import run_lib as L
    import verify_lib as V
    run = L.RUNS[run_name]
    P = V.paths(run)
    if not (P["items"].exists() and P["topics"].exists()):
        raise SystemExit(f"run `python src/analysis/07_llm_verify.py prepare --run {run_name}` first (it fixes the rows and topic cards)")
    items, topics = pd.read_parquet(P["items"]), pd.read_csv(P["topics"], encoding="utf-8-sig").fillna("")
    if P["sample_key"].exists() and not force:
        print(f"keep existing {P['sample_key'].relative_to(ROOT)} (use --force to draw a new sample, only before anybody starts)")
        return
    s = items.sample(n=n, random_state=42).reset_index(drop=True)          # simple random sample of rows, drawn before any answer is seen
    s["row"] = np.arange(1, n + 1)
    cards = topics.rename(columns={"label": "topic_label", "definition": "topic_definition", "keywords": "topic_keywords",
                                   "example_1": "topic_example_1", "example_2": "topic_example_2"})
    s = s.merge(cards, on="topic", how="left")
    s["text"] = s.text.str[:V.TEXT_CHARS]
    rest = n - overlap
    s["verifier"] = ["both"] * overlap + ["A"] * (rest // 2) + ["B"] * (rest - rest // 2)
    P["human"].mkdir(parents=True, exist_ok=True)
    for who_, seed in (("A", 1), ("B", 2)):
        part = s[s.verifier.isin([who_, "both"])].copy()
        part["fits"], part["notes"] = "", ""
        part = part.iloc[np.random.default_rng(seed).permutation(len(part))][V.SHEET_COLUMNS]
        path = P["human"] / V.sheet_name(who_, who)
        if path.exists() and not force:
            print(f"keep existing {path.relative_to(ROOT)} (use --force to rebuild)")
        else:
            V.write_sheet(part, path)
            print(f"wrote {path.relative_to(ROOT)} ({len(part)} rows)")
    P["out"].mkdir(parents=True, exist_ok=True)
    s[["row", "segment_id", "topic", "was_outlier", "verifier"]].to_csv(P["sample_key"], index=False)
    print(f"verification sample: {n} rows ({overlap} shared), {s.topic.nunique()} topics, {s.was_outlier.mean():.0%} reassigned outliers, "
          f"{s.influencer.nunique()} influencers; key -> {P['sample_key'].relative_to(ROOT)}")


def topic_sheets(force):
    sheet = pd.read_csv(RES / "coding_sheet_coder_A.csv", encoding="utf-8-sig").fillna("")
    sheet = sheet.drop(columns=[c for c in ("narrative_label", "group", "notes") if c in sheet])
    sheet["label"], sheet["notes"] = "", ""
    for coder, seed in (("A_moses", 1), ("B_frederick", 2)):
        order = np.random.default_rng(seed).permutation(len(sheet))
        write_new(T1 / f"coder_{coder}.csv", sheet.iloc[order], force)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", choices=["topics", "verify"])
    ap.add_argument("--run", default="full", help="for --only verify: the run (full)")
    ap.add_argument("--n-verify", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=0, help="for --only verify: rows both verifiers check (human-human kappa)")
    a = ap.parse_args()
    if a.only == "verify":
        verify_sheets(a.run, a.n_verify, a.overlap, a.force)
        raise SystemExit
    if a.only in (None, "topics"):
        topic_sheets(a.force)
