"""Shared by 07_llm_verify.py (an LLM checks every row), 04_labelling_kit.py (the human sample) and 05_label_agreement.py (kappa).

The question asked of the LLM and of the humans is the same, and is written once here (RUBRIC_EN for the LLM, RUBRIC_ID for the
humans, same content): does this one-minute segment fit the topic the topic model assigned to it? Answer yes or no.

Rows are identified by segment_id = "<video_id>:<seg_idx>". The text of a segment is rebuilt from the transcripts with
segments_lib.build_segments() (the topic-model output stores no text).
"""
import numpy as np
import pandas as pd

import run_lib as L
from common import ROOT

TAXONOMY = ROOT / "human_tasks/topic_labels/taxonomy.csv"
HUMAN_DIR = ROOT / "human_tasks/topic_verification"
VERDICTS = ("yes", "no")
N_EXAMPLES, EXAMPLE_CHARS, TEXT_CHARS = 2, 350, 2500

RUBRIC_EN = """Answer "yes" if the main content of the segment matches the assigned topic as described by its label, its keywords and \
its examples. Answer "no" if the segment is mainly about something else (another topic would describe it better), or if it is \
too fragmentary or garbled to be about the assigned topic.
- Judge the dominant content of the whole segment, not a single keyword. One matching word is not enough.
- The text is an automatic caption of spoken Indonesian: ignore spelling errors, filler words and missing punctuation.
- For a topic labelled non_content (channel boilerplate, promotion) or non_market (not about markets), answer "yes" if the segment \
really is that kind of content.
- Do not judge whether the speaker is right, only what the segment is about."""

RUBRIC_ID = """Jawab **`ya`** kalau isi utama potongan cocok dengan topik yang diberikan, menurut label, kata kunci dan contoh topik itu.
Jawab **`tidak`** kalau potongan itu terutama membahas hal lain (topik lain lebih cocok), atau terlalu terpotong/kacau untuk bisa disebut membahas topik itu.
- Nilai isi yang dominan di seluruh potongan, bukan satu kata kunci. Satu kata yang cocok belum cukup.
- Teks adalah teks otomatis dari ucapan: abaikan salah ketik, kata pengisi ("ee", "gitu") dan tanda baca yang hilang.
- Untuk topik berlabel `non_content` (pembuka/penutup kanal, promosi) atau `non_market` (bukan soal pasar): jawab `ya` kalau potongan itu memang konten semacam itu.
- Jangan menilai benar/salahnya pendapat pembicara, hanya apa yang dibahas."""


def paths(run):
    """Where every file of the verification step lives, for one run."""
    out = run.out / "verification"
    return dict(out=out, items=out / "items.parquet", system=out / "system_prompt.txt", topics=out / "topics.csv",
                answers=out / "deepseek/answers.jsonl", result=out / "deepseek/segment_verification_sample.parquet",
                llm_sample_key=out / "llm_sample_key.csv", estimates=out / "deepseek/precision_estimates.json",
                by_topic=out / "deepseek/precision_by_topic.csv",
                summary=out / "deepseek/verification_summary.json", sample_key=out / "human_sample_key.csv",
                human=HUMAN_DIR, agreement=out / "agreement")


VERIFIERS = {"A": "Moses", "B": "Frederick"}
SHEET_COLUMNS = ["row", "topic", "topic_label", "topic_definition", "topic_keywords", "text", "fits", "notes",
                 "topic_example_1", "topic_example_2", "influencer", "published"]


def sheet_name(who, names=None):
    names = dict(zip("AB", names)) if names else VERIFIERS
    return f"verifier_{who}_{names[who].lower()}.xlsx"


def write_sheet(df, path):
    """Excel sheet for a human verifier: wrapped text, frozen header, yellow `fits` column with a ya/tidak dropdown."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="verifikasi")
        ws = xw.sheets["verifikasi"]
        widths = dict(row=6, topic=7, topic_label=16, topic_definition=28, topic_keywords=28, text=90, fits=10, notes=30,
                      topic_example_1=50, topic_example_2=50, influencer=16, published=12)
        yellow = PatternFill("solid", fgColor="FFF2CC")
        dv = DataValidation(type="list", formula1='"ya,tidak"', allow_blank=True, showErrorMessage=True,
                            errorTitle="ya / tidak", error="Pilih ya atau tidak")
        ws.add_data_validation(dv)
        for j, c in enumerate(df.columns, 1):
            col = ws.cell(row=1, column=j).column_letter
            ws.column_dimensions[col].width = widths.get(c, 15)
            ws.cell(row=1, column=j).font = Font(bold=True)
            for i in range(2, len(df) + 2):
                cell = ws.cell(row=i, column=j)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if c == "fits":
                    cell.fill = yellow
            if c == "fits":
                dv.add(f"{col}2:{col}{len(df) + 1}")
        ws.freeze_panes = "B2"


def read_sheet(human_dir, who):
    """The filled sheet of verifier A or B (xlsx; a csv with the same stem is accepted too)."""
    hits = sorted(human_dir.glob(f"verifier_{who}*.xlsx")) or sorted(human_dir.glob(f"verifier_{who}*.csv"))
    hits = [h for h in hits if not h.name.startswith("~$")]          # Excel lock files
    if len(hits) != 1:
        raise SystemExit(f"expected one verifier_{who}* file in {human_dir}, found {[h.name for h in hits]}")
    p = hits[0]
    df = pd.read_excel(p, dtype=str) if p.suffix == ".xlsx" else pd.read_csv(p, dtype=str, encoding="utf-8-sig")
    return df.fillna(""), p.name


def segment_id(video_id, seg_idx):
    return video_id.astype(str) + ":" + seg_idx.astype(int).astype(str)


def topic_labels(run):
    """topic -> narrative label (empty dict if the topics have not been labelled yet)."""
    if not run.labels.exists():
        return {}
    lab = pd.read_csv(run.labels, encoding="utf-8-sig").fillna("")
    return {int(t): str(l) for t, l in zip(lab.topic, lab[run.label_col]) if str(l)}


def topic_keywords(run):
    """topic -> comma-separated top words, from the topic table the run wrote."""
    info = pd.read_csv(run.out / "topic_info.csv")
    return {int(t): w for t, w in zip(info.topic, info.top_words)}


def load_items(run):
    """One row per segment of the run: segment_id, video_id, seg_idx, influencer, published, topic, was_outlier, text."""
    from segments_lib import build_segments
    if not run.segments.exists():
        raise SystemExit(f"{run.segments} does not exist: run the topic model first (03_topics_full.py)")
    st = pd.read_parquet(run.segments)
    st["was_outlier"] = st.topic_was_outlier if "topic_was_outlier" in st else st.topic_raw == -1
    seg, _, _ = build_segments()
    st = st.merge(seg[["video_id", "seg_idx", "text"]], on=["video_id", "seg_idx"], how="left")
    missing = int(st.text.isna().sum())
    if missing:
        print(f"note: {missing} of {len(st)} rows have no transcript text any more (file moved or re-pulled); they are left out")
        st = st.dropna(subset=["text"])
    st["segment_id"] = segment_id(st.video_id, st.seg_idx)
    st["published"] = pd.to_datetime(st.published).dt.strftime("%Y-%m-%d")
    return st[["segment_id", "video_id", "seg_idx", "influencer", "published", "topic", "was_outlier", "text"]].reset_index(drop=True)


def topic_table(run, items, seed=0):
    """One row per topic: label, definition, keywords and N_EXAMPLES core (non-outlier) segments, the same for LLM and humans."""
    labels, words = topic_labels(run), topic_keywords(run)
    tax = pd.read_csv(TAXONOMY).set_index("label").definition.to_dict() if TAXONOMY.exists() else {}
    rng = np.random.default_rng(seed)
    rows = []
    for t in sorted(items.topic.unique()):
        core = items[(items.topic == t) & ~items.was_outlier]
        core = core if len(core) else items[items.topic == t]
        ex = core.iloc[rng.choice(len(core), size=min(N_EXAMPLES, len(core)), replace=False)].text
        lab = labels.get(int(t), "")
        rows.append(dict(topic=int(t), label=lab, definition=tax.get(lab, ""), keywords=words.get(int(t), ""),
                         **{f"example_{i}": e[:EXAMPLE_CHARS] for i, e in enumerate(ex, 1)}))
    return pd.DataFrame(rows)


def topic_card(r):
    head = f"Topic {r.topic}" + (f": {r.label} ({r.definition})" if r.label else "")
    ex = [getattr(r, c) for c in r.index if c.startswith("example_") and isinstance(getattr(r, c), str)]
    return "\n".join([head, f"  keywords: {r.keywords}"] + [f"  example: {e}" for e in ex])


def normalise_verdict(s):
    """Human sheets may say ya/tidak, y/n, yes/no; returns yes / no / '' (empty) / the raw value if invalid."""
    m = {"ya": "yes", "y": "yes", "yes": "yes", "1": "yes", "tidak": "no", "tdk": "no", "t": "no", "n": "no", "no": "no", "0": "no"}
    s = s.astype(str).str.strip().str.lower()
    return s.map(lambda v: m.get(v, v if v not in ("", "nan") else ""))
