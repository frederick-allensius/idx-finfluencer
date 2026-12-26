"""Extend the human verification sample from 1,000 to 2,000 rows: 1,000 rows each, no row shared between the two people.

Rows 1-1000 (Moses, verifier A) are the existing simple random sample (seed 42). Rows 1001-2000 (Frederick, verifier B) are a simple random
subset (seed 43) of the 12,764-row stratified LLM sample, so both language models have already answered every human row
(the 13,764 rows asked in llm_run/). The aim is to validate the LLM answers that the estimates are built on.
Writes human_sample_key.csv and the two Excel sheets (same layout as 04_labelling_kit.py). Run only while both sheets are blank.
Usage: python src/analysis/09_extend_human_sample.py [--force]
"""
import sys

import numpy as np
import pandas as pd

import run_lib as L
import verify_lib as V

run = L.RUNS["full"]
P = V.paths(run)
force = "--force" in sys.argv
key = pd.read_csv(P["sample_key"], dtype={"segment_id": str})
if len(key) != 1000 and not force:
    sys.exit(f"the key has {len(key)} rows (expected 1000): already extended? use --force to redo from the first 1000 rows")
key = key.iloc[:1000]
items = pd.read_parquet(P["items"])
topics = pd.read_csv(P["topics"], encoding="utf-8-sig").fillna("")
llm = set(pd.read_csv(P["llm_sample_key"], dtype={"segment_id": str}).segment_id)
pool = items[items.segment_id.isin(llm)]
new = pool.sample(n=1000, random_state=43).reset_index(drop=True)
old = items.set_index("segment_id").loc[key.segment_id].reset_index()
s = pd.concat([old, new], ignore_index=True)
s["row"] = np.arange(1, 2001)
s["verifier"] = ["A"] * 1000 + ["B"] * 1000
cards = topics.rename(columns={"label": "topic_label", "definition": "topic_definition", "keywords": "topic_keywords",
                               "example_1": "topic_example_1", "example_2": "topic_example_2"})
s = s.merge(cards, on="topic", how="left").sort_values("row").reset_index(drop=True)
s["text"] = s.text.str[:V.TEXT_CHARS]
assert s.segment_id.is_unique and set(s.segment_id[1000:]) <= llm and not (set(s.segment_id[:1000]) & llm)
for who, seed in (("A", 1), ("B", 2)):
    part = s[s.verifier == who].copy()
    part["fits"], part["notes"] = "", ""
    part = part.iloc[np.random.default_rng(seed).permutation(len(part))][V.SHEET_COLUMNS]
    V.write_sheet(part, P["human"] / V.sheet_name(who, ("Moses", "Frederick")))
    print(who, len(part), "rows", f"{part.topic.nunique()} topics")
s[["row", "segment_id", "topic", "was_outlier", "verifier"]].to_csv(P["sample_key"], index=False)
print(len(s), "rows;", f"{s.was_outlier.mean():.0%} reassigned outliers;", s.influencer.nunique(), "influencers")
