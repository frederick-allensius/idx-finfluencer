"""Coverage audit of the collected sample (paper Section III-A): who is eligible, how evenly the weeks are covered.

Uses only collection data (tracker.csv, pull_log.csv, youtube_videos_raw.parquet, channel_registry.csv, the transcripts), so it can
run before and independently of the topic model. It reports; people decide (the thresholds below are written to the summary).

  1. Eligibility per person: at least ELIGIBLE_MIN_VIDEOS videos that are about Indonesian equities (>= MARKET_PER_1K market terms per
     1,000 words in the transcript, the filter of 01_corpus.py) and have at least MIN_VIEWS views each. Counted on pulled videos
     (what is in the corpus now) and, as an upper bound, with the `to_review` videos that have enough views and length.
  2. Concentration: share of each person, effective number of influencers (1/HHI), Gini, share of the top person.
  3. Coverage over time: videos and active influencers per week and per quarter, and the share of weeks with at least one video.
  4. Channel mix: how many videos come from own channels, podcasts, media, brokerages.

Output: results/coverage/*.csv and COVERAGE_AUDIT.md.
Usage: python src/analysis/06_coverage_audit.py
"""
import json
import re

import numpy as np
import pandas as pd

from common import ROOT, MARKET_KW, PRIMARY

OUT = ROOT / "results/coverage"
MIN_VIEWS, ELIGIBLE_MIN_VIDEOS, MARKET_PER_1K, MIN_DURATION_S = 10_000, 10, 3.0, 180
VID = re.compile(r"v=([A-Za-z0-9_-]{11})")


def market_density(path):
    txt = " ".join(l.split("] ", 1)[1] for l in path.read_text(encoding="utf-8", errors="ignore").splitlines()
                   if l.startswith("[") and "] " in l)
    n = max(len(txt.split()), 1)
    return n, 1000 * len(MARKET_KW.findall(txt)) / n


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if n and x.sum() else float("nan")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / "tracker.csv", dtype=str).fillna("")
    tr["video_id"] = tr.video_link.str.extract(VID)
    tr["published"] = pd.to_datetime(tr.published, errors="coerce")
    raw = pd.read_parquet(ROOT / "data/raw/youtube_videos_raw.parquet",
                          columns=["video_id", "view_count", "duration_s", "channel_id"]).drop_duplicates("video_id")
    log = pd.read_csv(ROOT / "data/logs/pull_log.csv", dtype=str).fillna("").drop_duplicates("video_id")[["video_id", "channel_id", "content_kind"]]
    reg = pd.read_csv(ROOT / "data/raw/channel_registry.csv").drop_duplicates("channel_id")[["channel_id", "category"]]
    d = (tr.merge(raw.drop(columns="channel_id"), on="video_id", how="left").merge(log, on="video_id", how="left")
           .merge(reg, on="channel_id", how="left"))
    d["category"] = d.category.fillna("unknown")

    pulled = d[d.status == "pulled"].copy()
    dens = [market_density(ROOT / p) if (ROOT / p).is_file() else (np.nan, np.nan) for p in pulled.transcript_path]
    pulled["n_words"], pulled["market_per_1k"] = zip(*dens)
    pulled["about_equities"] = pulled.market_per_1k >= MARKET_PER_1K
    pulled["enough_views"] = pulled.view_count >= MIN_VIEWS
    pulled.drop(columns=["video_title", "pulled_by"]).to_csv(OUT / "pulled_videos_with_relevance.csv", index=False)

    # ---- 1. eligibility
    rev = d[(d.status == "to_review") & (d.view_count >= MIN_VIEWS) & (d.duration_s > MIN_DURATION_S)]
    e = pd.DataFrame({
        "n_tracker_videos": d.groupby("influencer").size(),
        "n_pulled": pulled.groupby("influencer").size(),
        "n_pulled_about_equities": pulled[pulled.about_equities].groupby("influencer").size(),
        "n_pulled_about_equities_10k_views": pulled[pulled.about_equities & pulled.enough_views].groupby("influencer").size(),
        "n_pulled_views_missing": pulled[pulled.view_count.isna()].groupby("influencer").size(),
        "n_to_review_10k_views_long": rev.groupby("influencer").size(),
    }).fillna(0).astype(int)
    e["eligible_now"] = e.n_pulled_about_equities_10k_views >= ELIGIBLE_MIN_VIDEOS
    e["eligible_if_all_to_review_included"] = (e.n_pulled_about_equities_10k_views + e.n_to_review_10k_views_long) >= ELIGIBLE_MIN_VIDEOS
    e = e.sort_values("n_pulled", ascending=False)
    e.to_csv(OUT / "eligibility_by_person.csv")

    # ---- 2. concentration
    share = pulled.groupby("influencer").size()
    share = (share / share.sum()).sort_values(ascending=False)
    conc = dict(n_influencers=int(len(share)), top1=str(share.index[0]), top1_share=float(share.iloc[0]), top3_share=float(share.head(3).sum()),
                effective_number_of_influencers=float(1 / (share ** 2).sum()), gini=gini(share.values),
                n_influencers_with_under_25_videos=int((pulled.groupby("influencer").size() < 25).sum()))
    share.rename("share_of_pulled_videos").to_csv(OUT / "concentration_by_person.csv")

    # ---- 3. coverage over time
    p = pulled.dropna(subset=["published"]).copy()
    p["day"] = p.published.dt.normalize()
    p["week"] = p.day - pd.to_timedelta(p.day.dt.weekday, unit="D")
    weeks = pd.date_range(pd.Timestamp(PRIMARY[0]) - pd.Timedelta(days=pd.Timestamp(PRIMARY[0]).weekday()), PRIMARY[1], freq="7D")
    wk = pd.DataFrame({"n_videos": p.groupby("week").size(), "n_influencers": p.groupby("week").influencer.nunique()}).reindex(weeks, fill_value=0)
    wk.index.name = "week_start"
    wk.to_csv(OUT / "coverage_by_week.csv")
    p["quarter"] = p.day.dt.to_period("Q").astype(str)
    pd.DataFrame({"n_videos": p.groupby("quarter").size(), "n_influencers": p.groupby("quarter").influencer.nunique()}).to_csv(OUT / "coverage_by_quarter.csv")

    w = wk.loc[:PRIMARY[1]]
    weeks_summary = dict(window=list(PRIMARY), weeks=len(w), share_weeks_with_video=float((w.n_videos > 0).mean()),
                         median_videos_per_week=float(w.n_videos.median()), median_influencers_per_week=float(w.n_influencers.median()),
                         videos_in_window=int(((p.day >= PRIMARY[0]) & (p.day <= PRIMARY[1])).sum()))
    # ---- 4. channel mix
    mix = pulled.groupby("category").size().rename("n_pulled_videos").to_frame()
    mix["share"] = mix.n_pulled_videos / mix.n_pulled_videos.sum()
    mix.sort_values("n_pulled_videos", ascending=False).to_csv(OUT / "channel_mix.csv")

    summary = dict(thresholds=dict(min_views=MIN_VIEWS, eligible_min_videos=ELIGIBLE_MIN_VIDEOS, market_terms_per_1k=MARKET_PER_1K),
                   n_tracker=len(d), n_pulled=len(pulled), n_pulled_views_missing=int(pulled.view_count.isna().sum()),
                   n_pulled_about_equities=int(pulled.about_equities.sum()), n_eligible_persons_now=int(e.eligible_now.sum()),
                   n_eligible_persons_if_all_review_included=int(e.eligible_if_all_to_review_included.sum()),
                   not_eligible_now=e[~e.eligible_now].index.tolist(), concentration=conc,
                   study_period=weeks_summary,
                   own_channel_share=float(mix.loc[mix.index.isin(["own", "own_org"]), "share"].sum()))
    (OUT / "coverage_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    md = [f"# Coverage audit ({pd.Timestamp.today():%Y-%m-%d})", "",
          "Generated by `src/analysis/06_coverage_audit.py`. It reports; the team decides what to do with it.", "",
          f"- Videos in the tracker: {len(d)}; pulled: {len(pulled)} ({int(pulled.about_equities.sum())} pass the market-term filter of "
          f"{MARKET_PER_1K:g} per 1,000 words); {int(pulled.view_count.isna().sum())} pulled videos have no view count.",
          f"- **Eligible persons** (>= {ELIGIBLE_MIN_VIDEOS} pulled equity videos with >= {MIN_VIEWS:,} views): "
          f"**{int(e.eligible_now.sum())} of {len(e)}** now, {int(e.eligible_if_all_to_review_included.sum())} if every long `to_review` video with enough views were included.",
          f"- Not eligible now: {', '.join(e[~e.eligible_now].index) or 'none'} (table: `eligibility_by_person.csv`).",
          f"- **Concentration:** {conc['top1']} supplies {conc['top1_share']:.0%} of pulled videos, the top three {conc['top3_share']:.0%}; effective number of influencers "
          f"{conc['effective_number_of_influencers']:.1f} of {conc['n_influencers']}; Gini {conc['gini']:.2f}.",
          f"- **Coverage:** {weeks_summary['share_weeks_with_video']:.0%} of the {weeks_summary['weeks']} weeks of the study period have at least one video; "
          f"median {weeks_summary['median_videos_per_week']:.0f} videos and {weeks_summary['median_influencers_per_week']:.0f} influencers per week."]
    md += [
           "", f"Own channels supply {summary['own_channel_share']:.0%} of pulled videos; see `channel_mix.csv`. Files: `coverage_by_week.csv`, `coverage_by_quarter.csv`, `concentration_by_person.csv`."]
    (OUT / "COVERAGE_AUDIT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
