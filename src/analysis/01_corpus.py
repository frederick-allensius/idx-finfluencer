"""Pulled transcripts -> cleaned 1-minute segments + per-video stock relevance.

Reads tracker.csv (status == pulled), parses transcripts/<person>/<file>.txt (lines "[mm:ss] text" or "[h:mm:ss] text"),
writes data/intermediate/segments.parquet and video_relevance.parquet.
Usage: python src/analysis/01_corpus.py
"""
import re

import numpy as np
import pandas as pd

from common import ROOT, MARKET_KW, week_start

INTER = ROOT / "data/intermediate"
INTER.mkdir(parents=True, exist_ok=True)
# 60 s: the embedding model reads 256 tokens (~1 min of speech); see results/segment_sensitivity.csv
SEG_SECONDS = 60
MIN_WORDS = 8
TS = re.compile(r"^\[(?:(\d+):)?(\d+):(\d+)\]\s*(.*)$")
NOISE = re.compile(r"\[(?:musik|music|tepuk tangan|applause|tertawa|laughter|sound)\]", re.I)

TICKERS = ("BBCA BBRI BMRI BBNI BRIS BTPS ARTO BBTN BNGA TLKM ISAT EXCL TOWR MTEL ASII UNVR ICBP INDF MYOR "
           "KLBF SIDO HMSP GGRM ADRO PTBA ITMG BYAN BUMI ANTM INCO MDKA TINS MEDC PGAS AKRA ELSA PGEO BREN "
           "AMMN GOTO BUKA EMTK BSDE CTRA SMRA PWON ASRI CPIN JPFA MAPI ACES ERAA AMRT MIDI INKP TKIM SMGR "
           "INTP UNTR HRUM DEWA ENRG PTRO CUAN BRMS PANI DSSA TPIA MBMA NCKL").split()
TICKER_RE = re.compile(r"\b(" + "|".join(TICKERS) + r")\b", re.I)


def parse(path):
    meta, segs = {}, []
    cur_start, cur = None, []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("#"):
            continue
        m = TS.match(line.strip())
        if not m:
            continue
        h, mi, s, text = m.groups()
        t = int(h or 0) * 3600 + int(mi) * 60 + int(s)
        text = NOISE.sub(" ", text).strip()
        if not text:
            continue
        b = t // SEG_SECONDS
        segs.append((b, t, text))
    out = {}
    for b, t, text in segs:
        out.setdefault(b, []).append(text)
    return {b: " ".join(v) for b, v in out.items()}


def main():
    tr = pd.read_csv(ROOT / "tracker.csv", dtype=str).fillna("")
    tr = tr[(tr.status == "pulled") & (tr.transcript_path != "")].copy()
    tr["video_id"] = tr.video_link.str.extract(r"v=([A-Za-z0-9_-]{11})")
    tr = tr.drop_duplicates("video_id")
    tr["published"] = pd.to_datetime(tr.published, errors="coerce")
    tr = tr.dropna(subset=["published", "video_id"])
    rows, vrows = [], []
    for r in tr.itertuples():
        p = ROOT / r.transcript_path
        if not p.exists() or p.suffix != ".txt":
            continue
        segs = parse(p)
        n_words = sum(len(v.split()) for v in segs.values())
        kept = {b: v for b, v in segs.items() if len(v.split()) >= MIN_WORDS}
        hits = [len(MARKET_KW.findall(v)) for v in kept.values()]
        tick = {t.upper() for v in kept.values() for t in TICKER_RE.findall(v)}
        vrows.append(dict(video_id=r.video_id, influencer=r.influencer, channel=r.channel, published=r.published,
                          title=r.video_title, n_words=n_words, n_segments=len(kept),
                          stock_relevance_score=float(np.mean([h > 0 for h in hits])) if hits else 0.0,
                          market_terms_per_1k_words=1000 * sum(hits) / max(n_words, 1),
                          mentioned_tickers=",".join(sorted(tick))))
        for b, v in kept.items():
            rows.append(dict(video_id=r.video_id, influencer=r.influencer, published=r.published,
                             seg_idx=b, start_s=b * SEG_SECONDS, text=v,
                             n_market_terms=len(MARKET_KW.findall(v))))
    seg = pd.DataFrame(rows)
    vid = pd.DataFrame(vrows)
    # length-independent rule: >= 3 market terms per 1,000 words. Below 3, 8 of 9 sampled videos were off-topic (self-help, talk shows);
    # at 3-6, 7 of 9 were still about stocks/crypto, so a higher cut would drop on-topic videos.
    vid["relevant_to_indonesian_equities"] = vid.market_terms_per_1k_words >= 3
    seg["week_start"] = week_start(seg.published)
    vid["week_start"] = week_start(vid.published)
    seg.to_parquet(INTER / "segments.parquet", index=False)
    vid.to_parquet(INTER / "video_relevance.parquet", index=False)
    print(f"videos parsed: {len(vid)} | segments (>= {MIN_WORDS} words): {len(seg)} | words: {int(vid.n_words.sum()):,}")
    print(f"relevant videos: {int(vid.relevant_to_indonesian_equities.sum())} / {len(vid)}")
    print(vid.stock_relevance_score.describe().round(2).to_string())
    print(vid.groupby("influencer").agg(videos=("video_id", "size"),
                                         relevant=("relevant_to_indonesian_equities", "sum")).sort_values("videos", ascending=False).head(12).to_string())


if __name__ == "__main__":
    main()
