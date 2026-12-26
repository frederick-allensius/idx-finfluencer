"""Agreement between two independent labelers: Cohen's kappa, disagreements, and the file the pipeline reads.

Two tasks (see human_tasks/README.md):

  topics  human_tasks/topic_labels/coder_A.csv + coder_B.csv  (column `label`)
          -> kappa, confusion matrix, disagreements to discuss, final_labels.csv (agreed topics pre-filled)
  verify  human_tasks/topic_verification/verifier_A_moses.xlsx + verifier_B_frederick.xlsx (column `fits`, ya/tidak) against the LLM's
          answers (07_llm_verify.py) on the same rows -> kappa (pooled, per verifier, core vs reassigned-outlier rows, human-human
          on shared rows if any), Gwet's AC1, confusion matrix, disagreements_with_llm.csv. Threshold kappa >= 0.61, fixed in advance.

  ai      the two AI raters (DeepSeek, Gemma; 07_llm_verify.py --rater) on the same rows -> kappa, AC1, agreement (all rows,
          the 200 human rows, the stratified rows, core vs reassigned outliers). No answers and no share of "yes" are written,
          so the result can be shown before the human sheets are done.

Usage:
  python src/analysis/05_label_agreement.py ai --run full     # AI vs AI (needs `collect` for both raters)
  python src/analysis/05_label_agreement.py topics            # after both coders have finished
  python src/analysis/05_label_agreement.py topics --check    # only check that final_labels.csv is complete
  python src/analysis/05_label_agreement.py verify --run full  # task 4: human verifiers vs the LLM on the 200-row sample
  python src/analysis/05_label_agreement.py topics --dir <folder> --out <folder>   # rehearsal on fake files

Outputs: results/labels/topics_agreement.json, *_confusion.csv; in the task folder: disagreements.csv, final_*.csv.
The two coder files are never modified.
"""
import argparse

import numpy as np
import importlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import ROOT

HT = ROOT / "human_tasks"
TASKS = {
    "topics": dict(dir=HT / "topic_labels", a="coder_A_moses.csv", b="coder_B_frederick.csv", key="topic",
                   allowed=lambda d: set(pd.read_csv(d / "taxonomy.csv").label), final="final_labels.csv"),
}



def read_labels(path, key, allowed):
    df = pd.read_csv(path, dtype={key: str}, encoding="utf-8-sig").fillna("")
    if "label" not in df:
        sys.exit(f"{path.name}: no `label` column")
    df["label"] = df.label.str.strip().str.lower()
    empty = df[df.label == ""][key].tolist()
    bad = df[(df.label != "") & ~df.label.isin(allowed)]
    if empty:
        sys.exit(f"{path.name}: {len(empty)} rows are not labelled yet (e.g. {key} {empty[:5]})")
    if len(bad):
        sys.exit(f"{path.name}: labels not in the allowed list {sorted(allowed)}:\n{bad[[key, 'label']].head(10)}")
    if df[key].duplicated().any():
        sys.exit(f"{path.name}: duplicated {key}")
    return df.set_index(key)


def check_final(task, d, final_name):
    p = d / final_name
    if not p.exists():
        sys.exit(f"{p} does not exist: run `05_label_agreement.py {task}` first")
    key = TASKS[task]["key"]
    f = pd.read_csv(p, dtype={key: str}, encoding="utf-8-sig").fillna("")
    allowed = TASKS[task]["allowed"](d)
    open_rows = f[(f.label == "") | ~f.label.isin(allowed)]
    if len(open_rows):
        sys.exit(f"{final_name}: {len(open_rows)} rows still open or invalid: {open_rows[key].head(10).tolist()}")
    info = ROOT / "results/topic_info.csv"
    if task == "topics" and info.exists():
        topics = set(pd.read_csv(info).topic.astype(str))
        if topics != set(f[key]):
            sys.exit(f"{final_name} does not cover the topics of results/topic_info.csv: missing {sorted(topics - set(f[key]))[:5]}, "
                     f"unknown {sorted(set(f[key]) - topics)[:5]}")
    print(f"{final_name}: complete ({len(f)} rows)")


def gwet_ac1(a, b):
    """Gwet's AC1 for two binary raters; reported next to kappa because kappa drops when one answer is very common."""
    pa = float((a == b).mean())
    pi = (float((a == "yes").mean()) + float((b == "yes").mean())) / 2
    pe = 2 * pi * (1 - pi)
    return (pa - pe) / (1 - pe) if pe < 1 else float("nan")


def pair_stats(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    k = cohen_kappa_score(a, b) if a.nunique() + b.nunique() > 2 else float("nan")
    return dict(n=len(a), observed_agreement=float((a == b).mean()), cohen_kappa=float(k), gwet_ac1=gwet_ac1(a, b),
                share_yes_first=float((a == "yes").mean()), share_yes_second=float((b == "yes").mean()))


def kappa_ci(a, b, reps=2000, seed=42):
    """95% percentile bootstrap interval for Cohen's kappa (rows resampled with replacement)."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(reps):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i])) + len(set(b[i])) > 2:
            ks.append(cohen_kappa_score(a[i], b[i]))
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return float(lo), float(hi)


def verify_main(run_name, force):
    """Human verifiers vs the LLM on the random sample of rows (task 4)."""
    import run_lib as L
    import verify_lib as V
    run = L.RUNS[run_name]
    P = V.paths(run)
    for f in (P["sample_key"], P["result"]):
        if not f.exists():
            sys.exit(f"{f} does not exist (04_labelling_kit.py --only verify / 07_llm_verify.py collect)")
    key = pd.read_csv(P["sample_key"])
    llm = pd.read_parquet(P["result"])[["segment_id", "fits", "reason"]].rename(columns={"fits": "llm", "reason": "llm_reason"})
    hum = []
    for who in ("A", "B"):
        df, name = V.read_sheet(P["human"], who)
        df["human"] = V.normalise_verdict(df.fits)
        if (df.human == "").any():
            sys.exit(f"{name}: {int((df.human == '').sum())} rows are not filled yet")
        bad = df[~df.human.isin(V.VERDICTS)]
        if len(bad):
            sys.exit(f"{name}: use ya/tidak only; invalid: {bad.fits.unique()[:5]}")
        df["row"], df["verifier"] = df.row.astype(int), who
        hum.append(df[["row", "verifier", "human", "notes"]])
    hum = pd.concat(hum).merge(key[["row", "segment_id", "topic", "was_outlier"]], on="row").merge(llm, on="segment_id", how="left")
    if hum.llm.isna().any():
        sys.exit(f"{int(hum.llm.isna().sum())} sample rows have no LLM answer: 07_llm_verify.py run --run {run_name} --sample-only, then collect")
    P["agreement"].mkdir(parents=True, exist_ok=True)
    res = dict(run=run_name, threshold_kappa=KAPPA_THRESHOLD, human_vs_llm_all=pair_stats(hum.human, hum.llm))
    res["human_vs_llm_all"]["kappa_ci95_bootstrap"] = kappa_ci(hum.human, hum.llm)
    second = P["out"] / "gemma" / P["result"].name
    if second.exists():                                # second AI rater (07_llm_verify.py --rater gemma)
        m = hum.merge(pd.read_parquet(second)[["segment_id", "fits"]].rename(columns={"fits": "gemma"}), on="segment_id", how="inner")
        res["human_vs_gemma_all"] = pair_stats(m.human, m.gemma)
        res["human_vs_gemma_all"]["kappa_ci95_bootstrap"] = kappa_ci(m.human, m.gemma)
    for who, g in hum.groupby("verifier"):
        res[f"verifier_{who}_vs_llm"] = pair_stats(g.human, g.llm)
    for flag, g in hum.groupby("was_outlier"):
        res["reassigned_outlier_rows" if flag else "core_rows"] = pair_stats(g.human, g.llm)
    both = hum.pivot_table(index="row", columns="verifier", values="human", aggfunc="first").dropna()
    if len(both):
        res["human_A_vs_human_B_overlap"] = pair_stats(both.A, both.B)
    res["llm_labels_accepted"] = bool(res["human_vs_llm_all"]["cohen_kappa"] >= KAPPA_THRESHOLD)
    (P["agreement"] / "verify_agreement.json").write_text(json.dumps(res, indent=2))
    pd.crosstab(hum.human.rename("human"), hum.llm.rename("llm")).to_csv(P["agreement"] / "verify_confusion.csv")
    dis = hum[hum.human != hum.llm]
    out = P["human"] / "disagreements_with_llm.csv"
    if out.exists() and not force:
        print(f"keep existing {out.relative_to(ROOT)} (--force to rebuild)")
    else:
        dis.to_csv(out, index=False, encoding="utf-8-sig")
    print(json.dumps(res, indent=2))
    print(f"\nCohen's kappa human vs LLM = {res['human_vs_llm_all']['cohen_kappa']:.3f} "
          f"({'meets' if res['llm_labels_accepted'] else 'does NOT meet'} the threshold {KAPPA_THRESHOLD}); "
          f"{len(dis)} disagreements -> {out.relative_to(ROOT)}")


def ai_main(run_name):
    """DeepSeek vs Gemma on the rows both answered. Only agreement statistics: blind-safe."""
    import run_lib as L
    import verify_lib as V
    run = L.RUNS[run_name]
    P = V.paths(run)
    second = P["out"] / "gemma" / P["result"].name
    for f in (P["result"], second):
        if not f.exists():
            sys.exit(f"{f} does not exist: 07_llm_verify.py collect --run {run_name} [--rater gemma]")
    a = pd.read_parquet(P["result"])[["segment_id", "fits", "was_outlier"]].rename(columns={"fits": "deepseek"})
    b = pd.read_parquet(second)[["segment_id", "fits"]].rename(columns={"fits": "gemma"})
    m = a.merge(b, on="segment_id")
    human = set(pd.read_csv(P["sample_key"]).segment_id)
    strat = set(pd.read_csv(P["llm_sample_key"]).segment_id)

    def stats(g):
        st = pair_stats(g.deepseek, g.gemma)
        return {k: v for k, v in st.items() if not k.startswith("share_yes")}     # blind rule: no share of "yes"
    res = dict(run=run_name, raters=["deepseek", "gemma"], rows_deepseek=len(a), rows_gemma=len(b), all_rows=stats(m),
               human_sample_rows=stats(m[m.segment_id.isin(human)]), stratified_rows=stats(m[m.segment_id.isin(strat)]),
               core_rows=stats(m[~m.was_outlier]), reassigned_outlier_rows=stats(m[m.was_outlier]))
    P["agreement"].mkdir(parents=True, exist_ok=True)
    (P["agreement"] / "ai_vs_ai_agreement.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "ai":
        ap = argparse.ArgumentParser()
        ap.add_argument("task")
        ap.add_argument("--run", default="full", choices=["full"])
        return ai_main(ap.parse_args().run)
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        ap = argparse.ArgumentParser()
        ap.add_argument("task")
        ap.add_argument("--run", default="full", choices=["full"])
        ap.add_argument("--force", action="store_true")
        a = ap.parse_args()
        return verify_main(a.run, a.force)
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--dir", help="folder with the two label files (default: the task folder in human_tasks/)")
    ap.add_argument("--out", help="folder for the results (default: results/labels)")
    ap.add_argument("--force", action="store_true", help="overwrite disagreements.csv and the final file even if they exist")
    ap.add_argument("--check", action="store_true", help="only check that the final label file is complete")
    a = ap.parse_args()
    T = TASKS[a.task]
    d = Path(a.dir) if a.dir else T["dir"]
    out = Path(a.out) if a.out else ROOT / "results/labels"
    if a.check:
        return check_final(a.task, d, T["final"])
    out.mkdir(parents=True, exist_ok=True)
    allowed = T["allowed"](d)
    A, B = read_labels(d / T["a"], T["key"], allowed), read_labels(d / T["b"], T["key"], allowed)
    if set(A.index) != set(B.index):
        sys.exit(f"the two files do not cover the same {T['key']}s: only in A {sorted(set(A.index) - set(B.index))[:5]}, "
                 f"only in B {sorted(set(B.index) - set(A.index))[:5]}")
    B = B.loc[A.index]
    la, lb = A.label, B.label
    kappa = cohen_kappa_score(la, lb)
    res = dict(task=a.task, n=len(A), observed_agreement=float((la == lb).mean()), cohen_kappa=float(kappa),
               n_disagreements=int((la != lb).sum()))
    if a.task == "topics" and "n_segments" in A:
        w = pd.to_numeric(A.n_segments, errors="coerce").fillna(0)
        res["segment_weighted_agreement"] = float(w[la == lb].sum() / w.sum())
        res["kappa_market_vs_excluded"] = float(cohen_kappa_score(la.isin(["non_market", "non_content"]),
                                                                  lb.isin(["non_market", "non_content"])))
    pd.crosstab(la.rename("coder_A"), lb.rename("coder_B")).to_csv(out / f"{a.task}_confusion.csv")

    if (d / T["final"]).exists() and not a.force:
        print(f"{T['final']} already exists: kappa is recomputed but disagreements.csv and {T['final']} are NOT overwritten "
              f"(they may hold your discussion). Use --force to rebuild them.")
        (out / f"{a.task}_agreement.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return
    keep = [c for c in A.columns if c in ("keywords", "n_segments", "share_pct", "text", "influencer", "published")]
    dis = A.loc[la != lb, keep].copy()
    dis["label_A"], dis["label_B"] = la[la != lb], lb[la != lb]
    dis["notes_A"] = A.loc[la != lb].get("notes", "")
    dis["notes_B"] = B.loc[la != lb].get("notes", "")
    dis["final_label"] = ""
    dis.reset_index().to_csv(d / "disagreements.csv", index=False, encoding="utf-8-sig")

    final = pd.DataFrame({"label": la.where(la == lb, "")})
    final["decided_by"] = ["agreed" if x else "" for x in (la == lb)]
    final.reset_index().to_csv(d / T["final"], index=False, encoding="utf-8-sig")

    (out / f"{a.task}_agreement.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\n{res['n_disagreements']} disagreements -> {d / 'disagreements.csv'}\n"
          f"Discuss them (disagreements.csv is only an aid), then write the agreed label into {T['final']}: column `label`, decided_by=`discussed`.\n"
          f"Then run:  python src/analysis/05_label_agreement.py {a.task} --check")


if __name__ == "__main__":
    main()
