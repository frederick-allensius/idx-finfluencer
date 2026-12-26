"""Paths of the topic-model run, shared by the verification scripts (09, 12, 13) and the labelling scripts (06, 07)."""
from dataclasses import dataclass
from pathlib import Path

from common import ROOT

INTER = ROOT / "data/intermediate"


@dataclass
class Run:
    name: str
    segments: Path      # segment_topics.parquet written by 03_topics_full.py
    labels: Path        # agreed topic labels (human_tasks/topic_labels/final_labels.csv)
    label_col: str
    out: Path           # results folder


RUNS = {
    "full": Run("full", INTER / "segment_topics.parquet", ROOT / "human_tasks/topic_labels/final_labels.csv", "label", ROOT / "results"),
}
