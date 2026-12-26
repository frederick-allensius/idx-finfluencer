"""Narrative-group shares over time: five-day prevalence, surge episodes, mix per influencer, pooled versus equal weight.

Every topic has a group (human_tasks/topic_labels/final_labels.csv). For each IDX trading day (data/raw/idx_trading_days.csv, dates only)
the prevalence of a group is its share of the segments published in the five calendar days before that day:
  - equal weight: the share is computed per active influencer and then averaged over influencers (main);
  - pooled: all segments count once.
Groups `non_content` and `non_market` are left out of the shares.
A surge is a day on which a group's prevalence exceeds the mean of the previous 40 trading days by two standard deviations;
consecutive days form one episode. For each episode the influencer who supplies most of the group's segments in the window is reported.

Output: results/topic_shares/ (daily prevalence, topic_surges.csv, by_influencer.csv, equal_vs_pooled.csv, summary.json).
Usage: python src/analysis/10_topic_shares.py
"""
import json

import numpy as np
import pandas as pd

from common import ROOT, PRIMARY
from run_lib import RUNS

WIN, BASE, SD = 5, 40, 2.0
EXCLUDED = {"non_content", "non_market"}
OUT = ROOT / "results/topic_shares"


def load_segments():
    run = RUNS["full"]
    seg = pd.read_parquet(run.segments)
    lab = pd.read_csv(run.labels, dtype={"topic": int}, encoding="utf-8-sig").rename(columns={run.label_col: "narrative"})[["topic", "narrative"]]
    seg = seg.merge(lab, on="topic", how="left")
    assert not seg.narrative.isna().any(), "a topic has no label"
    seg["day"] = pd.to_datetime(seg.published).dt.normalize()
    return seg[["video_id", "influencer", "day", "narrative"]]


def counts_array(seg, start, end):
    """C[day, influencer, group]: segment counts over consecutive calendar days."""
    s = seg[~seg.narrative.isin(EXCLUDED)]
    days = pd.date_range(min(pd.Timestamp(start), s.day.min()), max(pd.Timestamp(end), s.day.max()), freq="D")
    infl, narr = sorted(s.influencer.unique()), sorted(s.narrative.unique())
    C = np.zeros((len(days), len(infl), len(narr)))
    g = s.groupby(["day", "influencer", "narrative"]).size().reset_index(name="n")
    C[days.get_indexer(g.day), [infl.index(i) for i in g.influencer], [narr.index(k) for k in g.narrative]] = g.n.values
    return days, narr, C


def daily_prevalence(seg, td, weighting):
    """Prevalence of every group on every trading day in `td`, from the WIN calendar days before it (no look-ahead)."""
    days, narr, C = counts_array(seg, td.min() - pd.Timedelta(days=WIN + 1), td.max())
    cs = np.concatenate([np.zeros((1,) + C.shape[1:]), C.cumsum(0)])
    rows = []
    for d in td:
        W = cs[days.get_loc(d - pd.Timedelta(days=1)) + 1] - cs[days.get_loc(d - pd.Timedelta(days=WIN))]
        if weighting == "pooled":
            tot = W.sum()
            sh, n = (W.sum(0) / tot if tot else np.full(len(narr), np.nan)), int((W.sum(1) > 0).sum())
        else:
            T = W.sum(1)
            act = T > 0
            sh, n = (np.nanmean(W[act] / T[act, None], axis=0) if act.any() else np.full(len(narr), np.nan)), int(act.sum())
        rows.append({**dict(zip(narr, sh)), "n_influencers": n})
    return pd.DataFrame(rows, index=td)


def surges(P):
    prior_mean = P.shift(1).rolling(BASE, min_periods=BASE // 2).mean()
    prior_sd = P.shift(1).rolling(BASE, min_periods=BASE // 2).std()
    flag = P > prior_mean + SD * prior_sd
    out = []
    for k in P:
        f = flag[k].fillna(False)
        grp = (f != f.shift()).cumsum()
        for _, g in f[f].groupby(grp[f]):
            days = g.index
            peak = P.loc[days, k].idxmax()
            out.append(dict(narrative=k, first_day=days[0].date(), last_day=days[-1].date(), n_days=len(days), peak_day=peak.date(),
                            peak_prevalence=P.loc[peak, k], prior_mean=prior_mean.loc[peak, k],
                            z_at_peak=(P.loc[peak, k] - prior_mean.loc[peak, k]) / prior_sd.loc[peak, k]))
    return pd.DataFrame(out)


def add_top_influencer(S, seg):
    """Which influencer supplies most of the group's segments in the five days before the peak day (is a surge one voice?)."""
    tops, shares = [], []
    for r in S.itertuples():
        d = pd.Timestamp(r.peak_day)
        w = seg[(seg.narrative == r.narrative) & (seg.day >= d - pd.Timedelta(days=WIN)) & (seg.day <= d - pd.Timedelta(days=1))]
        vc = w.influencer.value_counts(normalize=True)
        tops.append(vc.index[0] if len(vc) else ""), shares.append(float(vc.iloc[0]) if len(vc) else np.nan)
    S["top_influencer"], S["top_influencer_share_of_window_segments"] = tops, shares
    return S


def jsd(p, q):
    p, q = np.asarray(p, float) + 1e-12, np.asarray(q, float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum())


def by_influencer(seg):
    s = seg[~seg.narrative.isin(EXCLUDED)]
    cnt = s.groupby(["influencer", "narrative"]).size().unstack(fill_value=0)
    sh = cnt.div(cnt.sum(axis=1), axis=0)
    overall = cnt.sum() / cnt.values.sum()
    meta = s.groupby("influencer").agg(n_segments=("video_id", "size"), n_videos=("video_id", "nunique"), first_day=("day", "min"), last_day=("day", "max"))
    meta["divergence_from_overall_jsd"] = [jsd(sh.loc[i], overall) for i in sh.index]
    return meta.join(sh.add_prefix("share_")).sort_values("n_segments", ascending=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seg = load_segments()
    cal = pd.to_datetime(pd.read_csv(ROOT / "data/raw/idx_trading_days.csv").date)
    td = pd.DatetimeIndex(cal[(cal >= PRIMARY[0]) & (cal <= PRIMARY[1])])
    E, Po = daily_prevalence(seg, td, "equal"), daily_prevalence(seg, td, "pooled")
    nc = [c for c in E if c != "n_influencers"]
    E.to_csv(OUT / "daily_prevalence_equal_weight.csv"), Po.to_csv(OUT / "daily_prevalence_pooled.csv")
    S = add_top_influencer(surges(E[nc]), seg)
    S.to_csv(OUT / "topic_surges.csv", index=False)
    meta = by_influencer(seg)
    meta.to_csv(OUT / "by_influencer.csv")
    cmp = pd.DataFrame({"mean_equal_weight": E[nc].mean(), "mean_pooled": Po[nc].mean(),
                        "daily_correlation": [E[c].corr(Po[c]) for c in nc],
                        "mean_abs_difference": [(E[c] - Po[c]).abs().mean() for c in nc],
                        "max_abs_difference": [(E[c] - Po[c]).abs().max() for c in nc]})
    cmp.to_csv(OUT / "equal_vs_pooled.csv")
    s = seg[~seg.narrative.isin(EXCLUDED)]
    summary = dict(window=list(PRIMARY), n_trading_days=len(td), median_active_influencers=float(E.n_influencers.median()),
                   n_segments_in_shares=len(s), n_influencers=int(s.influencer.nunique()),
                   most_prolific_influencer=str(meta.index[0]), most_prolific_share_of_segments=float(meta.n_segments.iloc[0] / meta.n_segments.sum()),
                   n_surge_episodes=int(len(S)), surge_episodes_dominated_by_one_influencer=int((S.top_influencer_share_of_window_segments > 0.5).sum()),
                   median_surge_days=float(S.n_days.median()), largest_group_equal_weight=str(E[nc].mean().idxmax()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
