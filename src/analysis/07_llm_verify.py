"""LLM verification of the topic model on a random sample: does a one-minute segment fit the topic it was assigned? (yes / no)

The topic model gives every segment a topic. An LLM (DeepSeek, through the OpenRouter API) reads the segment and the description of
its topic (label, keywords, two core examples; the same card the humans see) and answers yes or no with a one-sentence reason.
Two people then check a random sample of 200 rows blind (04_labelling_kit.py --only verify) and 05_label_agreement.py verify computes
Cohen's kappa between them and the LLM.

The LLM does NOT check every row (cost). It checks a stratified random sample (core vs reassigned outliers, proportional by topic,
SAMPLE_FRACTION of each stratum, paper Section "Sample for the model check") plus the 200 human rows.
The result estimates the share of segments that fit their topic; no row is dropped from the shares (see precision_estimates.json).

Steps (each writes to <run out>/verification/):
  prepare   build the rows and the frozen system prompt; print the number of requests and an estimated cost. No API call.
  sample    draw the stratified sample (seed 42) -> llm_sample_key.csv. No API call. Never overwritten unless --force.
  run       send the rows to OpenRouter (parallel requests, resumable: answers are appended to answers.jsonl as they arrive,
            rows already answered are skipped, so an interrupted run is continued by running it again).
  collect   <rater>/answers.jsonl -> <rater>/segment_verification_sample.parquet, verification_summary.json, precision_estimates.json (+ by topic).

Two AI raters: --rater deepseek (main, default) or --rater gemma (second, independent); same rows, same prompt, own files
(gemma/answers.jsonl, ...). After every run the answers file is copied to <rater>/backup/ with a time stamp.
Options: --run full   --model (default: a dated DeepSeek version, so the paper can name exactly what ran)
         --sample-only      only the rows of the human sample (cheap test of the whole chain)
         --sample           the stratified sample + the human rows (the real run)    --max-cost USD   stop when this much is spent
         --limit N          only the first N rows (smoke test)      --workers N   parallel requests (default 8)
Credentials: OPENROUTER_API_KEY in .env (gitignored). Temperature 0 (Gemma: set if the provider accepts it). The prompt and the model are written to the summary.
Usage: python src/analysis/07_llm_verify.py prepare --run full
       python src/analysis/07_llm_verify.py run --run full --sample-only
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

import run_lib as L
import verify_lib as V

load_dotenv(L.ROOT / ".env")
Z, SEED = 1.96, 42
SAMPLE_FRACTION = 0.20                # share of each stratum (core / reassigned outlier) that the language models check (second run: 20%)
URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1017"      # dated version (not a "latest" alias), chosen 2026-12-07
# Two independent AI raters answer the same rows with the same prompt; their answers are kept in separate files.
# "deepseek" is the main rater (file names without suffix); "gemma" is the second rater (Google Gemma 4 31B; chosen 2026-12-25 for a different model family than DeepSeek at a low price;
# the first run used Mistral, see human_tasks/_v1_archive and results_v1_archive).
RATERS = {"deepseek": MODEL, "gemma": "google/gemma-4-31b-it"}
PRICE = {"deepseek/deepseek-v4.1-flash-1017": (0.02, 0.20),     # USD per million tokens (input, output), OpenRouter list 2026-12-07
         "google/gemma-4-31b-it": (0.069, 0.115)}               # OpenRouter list 2026-12-25
# No provider of these models on OpenRouter accepts `temperature` (404 "no endpoints" with require_parameters, tested
# 2026-12-20): they run at the provider's default temperature with a fixed seed instead.
NO_TEMPERATURE = set()
SCHEMA = {"type": "object", "properties": {"fits": {"type": "string", "enum": ["yes", "no"]},
                                           "reason": {"type": "string"}},
          "required": ["fits", "reason"], "additionalProperties": False}


def system_prompt(topics):
    cards = "\n\n".join(V.topic_card(r) for _, r in topics.iterrows())
    return ("You check the output of a topic model fitted to transcripts of Indonesian YouTube videos by financial influencers. "
            "Each one-minute transcript segment was assigned one topic. Decide whether the segment fits the topic it was assigned.\n\n"
            f"{V.RUBRIC_EN}\n\nReply in JSON with fits (\"yes\" or \"no\") and reason (one short sentence in English).\n\n"
            f"The topics:\n\n{cards}")


def user_message(r):
    return f"Assigned topic: {r.topic}\n\nSegment:\n<segment>\n{r.text[:V.TEXT_CHARS]}\n</segment>"


def body(r, system, model):
    b = {"model": model, "temperature": 0, "max_tokens": 1500,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_message(r)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA}},
            "reasoning": {"effort": "low"},
            "provider": {"require_parameters": True}}     # only providers that honour the JSON schema
    if model in NO_TEMPERATURE:
        b.pop("temperature")
        b["seed"] = SEED
    return b


def rater_paths(P, rater):
    """Every rater has its own folder under verification/ (deepseek/, gemma/) with the same file names."""
    P = dict(P)
    for k in ("answers", "result", "estimates", "by_topic", "summary"):
        P[k] = P["out"] / rater / P[k].name
    (P["out"] / rater).mkdir(parents=True, exist_ok=True)
    return P


def backup_answers(P):
    """Copy the answers file to <rater>/backup/ with a time stamp (answers cost money; the folder is gitignored)."""
    if not P["answers"].exists():
        return
    import shutil
    b = P["out"] / "backup"
    b.mkdir(exist_ok=True)
    dst = b / f"{P['answers'].stem}_{time.strftime('%Y%m%d-%H%M%S')}{P['answers'].suffix}"
    shutil.copy2(P["answers"], dst)
    print(f"backup -> {dst.relative_to(L.ROOT)}")


def prepare(run, P, a):
    items = V.load_items(run)
    topics = V.topic_table(run, items)
    if (topics.label == "").all():
        print("note: the topics have no labels yet; the LLM sees keywords and examples only. Label them first if you can (task 1).")
    P["out"].mkdir(parents=True, exist_ok=True)
    items.to_parquet(P["items"], index=False)
    topics.to_csv(P["topics"], index=False, encoding="utf-8-sig")
    system = system_prompt(topics)
    P["system"].write_text(system, encoding="utf-8")
    n = len(items)
    sys_tok, seg_tok = len(system) / 3.5, items.text.str.len().clip(upper=V.TEXT_CHARS).mean() / 3.5 + 30
    print(f"{n} rows, {items.topic.nunique()} topics, {items.was_outlier.mean():.1%} of rows were HDBSCAN outliers before reassignment")
    print(f"system prompt ~{sys_tok:,.0f} tokens, segment ~{seg_tok:,.0f} tokens per request")
    for m, (pi, po) in PRICE.items():
        cost = n * ((sys_tok + seg_tok) * pi + 300 * po) / 1e6      # ~300 output tokens incl. reasoning (assumption), no caching
        print(f"  rough cost {m}: ~${cost:,.2f} for all {n} rows, ~${cost * 200 / n:,.3f} for the 200-row sample")
    print(f"wrote {P['items'].relative_to(L.ROOT)}, {P['system'].relative_to(L.ROOT)}, {P['topics'].relative_to(L.ROOT)}")


def cochran(N, d, z=Z, p=0.5):
    """Sample size for a proportion with margin d and finite-population correction (Cochran 1977)."""
    n0 = z * z * p * (1 - p) / d ** 2
    return math.ceil(n0 / (1 + (n0 - 1) / N))


def draw_sample(items, exclude=()):
    """Stratified random sample: strata core / reassigned outlier, 20% of each stratum, proportional across topics.

    Rows in `exclude` (the 200 human rows) are never drawn, so the two samples share no row (paper, Section "Sample for the
    model check"). Sizes and weights still use the full stratum size N_h: the human rows are part of the population.
    """
    rng = np.random.default_rng(SEED)
    exclude = set(exclude)
    parts = []
    for name, is_out in (("outlier", True), ("core", False)):
        g_all = items[items.was_outlier == is_out]
        N_h = len(g_all)
        n_h = math.ceil(SAMPLE_FRACTION * N_h)          # a fixed share of each stratum, proportional across topics
        want = (g_all.topic.value_counts() / N_h * n_h)     # proportional allocation by topic
        g = g_all[~g_all.segment_id.isin(exclude)]
        take = np.maximum(np.floor(want).astype(int), 1)
        rest = n_h - take.sum()
        order = (want - np.floor(want)).sort_values(ascending=False).index   # largest remainders first
        for t in order[:max(rest, 0)]:
            take[t] += 1
        for t, k in take.items():
            gt = g[g.topic == t]
            idx = rng.choice(len(gt), size=min(int(k), len(gt)), replace=False)
            parts.append(gt.iloc[idx].assign(stratum=name, N_h=N_h, n_h=n_h))
    return pd.concat(parts)[["segment_id", "topic", "was_outlier", "stratum", "N_h", "n_h"]].reset_index(drop=True)


def sample_step(run, P, a):
    if P["llm_sample_key"].exists() and not a.force:
        sys.exit(f"{P['llm_sample_key']} exists; it is never redrawn unless --force (answers may already refer to it)")
    if not P["items"].exists():
        sys.exit("run `prepare` first")
    if not P["sample_key"].exists():
        sys.exit(f"{P['sample_key']} does not exist: make the human sample first (04_labelling_kit.py --only verify), "
                 "so the stratified sample can leave its rows out")
    items = pd.read_parquet(P["items"], columns=["segment_id", "topic", "was_outlier"])
    human = set(pd.read_csv(P["sample_key"]).segment_id)
    smp = draw_sample(items, exclude=human)
    assert not human & set(smp.segment_id), "the stratified sample overlaps the human rows"
    smp.to_csv(P["llm_sample_key"], index=False)
    print(f"{len(items)} rows: {int(items.was_outlier.sum())} reassigned outliers, {int((~items.was_outlier).sum())} core")
    for st, g in smp.groupby("stratum"):
        print(f"  stratum {st}: N={g.N_h.iloc[0]}, n={len(g)} (target {g.n_h.iloc[0]}), topics covered {g.topic.nunique()}")
    print(f"total {len(smp)} rows, none of the {len(human)} human rows (those are asked separately, for kappa) -> {P['llm_sample_key'].relative_to(L.ROOT)}")


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def estimates(out, items_all, P, run):
    """Stratified estimate of the share of segments that fit their topic, with 95% CI, by stratum and by topic."""
    key = pd.read_csv(P["llm_sample_key"])
    s = key.merge(out[["segment_id", "fits"]], on="segment_id", how="inner")
    s["y"] = (s.fits == "yes").astype(int)
    N = len(items_all)
    tot_var, pi, res = 0.0, 0.0, {}
    for st, g in s.groupby("stratum"):
        N_h, n_h, k = int(g.N_h.iloc[0]), len(g), int(g.y.sum())
        ph = k / n_h
        W = N_h / N
        pi += W * ph
        tot_var += W * W * (1 - n_h / N_h) * ph * (1 - ph) / max(n_h - 1, 1)
        lo, hi = wilson(k, n_h)
        res[st] = dict(N=N_h, n_answered=n_h, n_planned=int(g.n_h.iloc[0]), share_fit=ph, wilson_lo=lo, wilson_hi=hi)
    se = math.sqrt(tot_var)
    res["overall"] = dict(N=N, n_answered=len(s), share_fit=pi, ci_lo=pi - Z * se, ci_hi=pi + Z * se, se=se)
    by = (s.groupby(["topic", "stratum"]).y.agg(n="size", n_fit="sum").reset_index())
    by["share_fit"] = by.n_fit / by.n
    by[["wilson_lo", "wilson_hi"]] = [wilson(k, n) for k, n in zip(by.n_fit, by.n)]
    by.to_csv(P["by_topic"], index=False)
    P["estimates"].write_text(json.dumps(res, indent=2))
    return res


def done_ids(P):
    if not P["answers"].exists():
        return set()
    with open(P["answers"], encoding="utf-8") as f:
        return {d["segment_id"] for d in map(json.loads, f) if d.get("fits") in V.VERDICTS}


def ask(session, key, r, system, model, tries=5):
    err = "rate limited or server error on every try"
    for k in range(tries):
        try:
            resp = session.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body(r, system, model), timeout=120)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** k * 3)
                continue
            resp.raise_for_status()
            d = resp.json()
            msg = d["choices"][0]["message"]["content"]
            v = json.loads(msg)
            if v.get("fits") not in V.VERDICTS:
                raise ValueError(f"bad verdict {v}")
            u = d.get("usage", {})
            return dict(segment_id=r.segment_id, fits=v["fits"], reason=v.get("reason", ""), model=d.get("model", model),
                        provider=d.get("provider", ""), prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                        cost=u.get("cost"), answered=time.strftime("%Y-%m-%d %H:%M:%S"))
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as e:   # TypeError: empty content
            err = str(e)[:200]
            time.sleep(2 ** k)
    return dict(segment_id=r.segment_id, fits="", error=err)


def run_step(run, P, a):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set: put `OPENROUTER_API_KEY=...` in the .env file at the repo root")
    if not P["items"].exists():
        sys.exit("run `prepare` first")
    items = pd.read_parquet(P["items"])
    system = P["system"].read_text(encoding="utf-8")
    if a.sample_only or a.sample:
        if not P["sample_key"].exists():
            sys.exit(f"{P['sample_key']} does not exist: run `04_labelling_kit.py --only verify --run {run.name}` first")
        ids = set(pd.read_csv(P["sample_key"]).segment_id)
        if a.sample:
            if not P["llm_sample_key"].exists():
                sys.exit("run `sample` first")
            ids |= set(pd.read_csv(P["llm_sample_key"]).segment_id)
        items = items[items.segment_id.isin(ids)]
    else:
        sys.exit("refusing to ask all rows: the design checks a sample. Use --sample (or --sample-only, or --limit for a smoke test)") if not a.limit and not a.all_rows else None
    items = items[~items.segment_id.isin(done_ids(P))]
    if a.limit:
        items = items.head(a.limit)
    if not len(items):
        sys.exit("nothing left to ask: run `collect`")
    print(f"asking {a.model} about {len(items)} rows with {a.workers} parallel requests ...")
    lock, n_ok, n_bad, cost = threading.Lock(), 0, 0, 0.0
    session = requests.Session()
    with open(P["answers"], "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(ask, session, key, r, system, a.model) for r in items.itertuples()]
        for i, fu in enumerate(as_completed(futs), 1):
            d = fu.result()
            with lock:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
            n_ok += d["fits"] in V.VERDICTS
            n_bad += d["fits"] not in V.VERDICTS
            cost += d.get("cost") or 0
            if a.max_cost and cost >= a.max_cost:
                print(f"  cost cap ${a.max_cost} reached: stopping (answers so far are saved; run again to continue)")
                for g in futs:
                    g.cancel()
                break
            if i % 100 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} answered ({n_bad} failed), cost so far ${cost:.4f}", flush=True)
    print(f"done: {n_ok} answers, {n_bad} failed (run again to retry them), then `collect`")
    backup_answers(P)


def collect(run, P, a):
    items = pd.read_parquet(P["items"])
    rows = [json.loads(l) for l in open(P["answers"], encoding="utf-8")]
    ans = pd.DataFrame(rows)
    ans = ans[ans.fits.isin(V.VERDICTS)].drop_duplicates("segment_id", keep="last")
    out = items.drop(columns="text").merge(ans, on="segment_id", how="inner")
    out.to_parquet(P["result"], index=False)
    est = estimates(out, items, P, run) if P["llm_sample_key"].exists() else None
    by_topic = out.groupby("topic").fits.apply(lambda s: (s == "yes").mean()).rename("share_yes")
    summary = dict(run=run.name, provider="OpenRouter", model=sorted(out.model.unique().tolist()),
                   temperature=f"provider default (not settable), seed {SEED}" if a.model in NO_TEMPERATURE else 0, rater=a.rater,
                   rows_in_run=len(items), rows_answered=len(out),
                   design="stratified random sample (core / reassigned outlier) + human rows; not all rows were asked",
                   share_yes=float((out.fits == "yes").mean()),
                   share_yes_core_rows=float((out[~out.was_outlier].fits == "yes").mean()) if (~out.was_outlier).any() else None,
                   share_yes_reassigned_outliers=float((out[out.was_outlier].fits == "yes").mean()) if out.was_outlier.any() else None,
                   share_yes_by_topic=by_topic.round(3).to_dict(), total_cost_usd=float(pd.to_numeric(out.get("cost"), errors="coerce").sum()),
                   system_prompt_file=str(P["system"].relative_to(L.ROOT)), output=str(P["result"].relative_to(L.ROOT)))
    if est:
        summary["precision_estimate_file"] = str(P["estimates"].relative_to(L.ROOT))
    P["summary"].write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {P['result'].relative_to(L.ROOT)} ({len(out)} rows) and {P['summary'].relative_to(L.ROOT)}")
    print("(the answers are not printed here: the human verifiers must not see them before their sheets are filled)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "sample", "run", "collect"])
    ap.add_argument("--run", choices=list(L.RUNS), required=True)
    ap.add_argument("--rater", choices=list(RATERS), default="deepseek",
                    help="which AI rater (model and answer files); default deepseek, the main rater")
    ap.add_argument("--model", help="override the rater's model (normally not needed)")
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--all-rows", action="store_true", help="ask every row (not the design; costs ~$10 for the full run)")
    ap.add_argument("--max-cost", type=float)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.model = a.model or RATERS[a.rater]
    run = L.RUNS[a.run]
    {"prepare": prepare, "sample": sample_step, "run": run_step, "collect": collect}[a.step](run, rater_paths(V.paths(run), a.rater), a)


if __name__ == "__main__":
    main()
