"""Ask one AI rater (deepseek or gemma) whether each segment fits its topic. Standalone: needs only pandas and requests.

Usage:  python run_llm.py --rater deepseek --max-cost 5
        python run_llm.py --rater gemma --max-cost 8
        python run_llm.py --rater gemma --limit 10          (smoke test)
The key is read from the environment variable OPENROUTER_API_KEY or from a file `.env` next to this script.
Answers go to out/answers_<rater>.jsonl, one line per row. Run again to continue: rows with a valid answer are skipped, failed rows are retried.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
URL = "https://openrouter.ai/api/v1/chat/completions"
RATERS = {"deepseek": "deepseek/deepseek-v4.1-flash-1017", "gemma": "google/gemma-4-31b-it"}
TEXT_CHARS = 2500
SCHEMA = {"type": "object", "properties": {"fits": {"type": "string", "enum": ["yes", "no"]}, "reason": {"type": "string"}},
          "required": ["fits", "reason"], "additionalProperties": False}


def sha(text):
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def load_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    env = HERE / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def body(topic, text, system, model):
    return {"model": model, "temperature": 0, "max_tokens": 1500,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"Assigned topic: {topic}\n\nSegment:\n<segment>\n{text[:TEXT_CHARS]}\n</segment>"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA}},
            "reasoning": {"effort": "low"},
            "provider": {"require_parameters": True}}


def ask(session, key, r, system, model, tries=5):
    err = "rate limited or server error on every try"
    for k in range(tries):
        try:
            resp = session.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body(r.topic, r.text, system, model), timeout=120)
            if resp.status_code == 402:
                return dict(segment_id=r.segment_id, fits="", error="402 payment required: no credit left", stop=True)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** k * 3)
                continue
            resp.raise_for_status()
            d = resp.json()
            v = json.loads(d["choices"][0]["message"]["content"])
            if v.get("fits") not in ("yes", "no"):
                raise ValueError(f"bad verdict {v}")
            u = d.get("usage", {})
            return dict(segment_id=r.segment_id, fits=v["fits"], reason=v.get("reason", ""), model=d.get("model", model),
                        provider=d.get("provider", ""), prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                        cost=u.get("cost"), answered=time.strftime("%Y-%m-%d %H:%M:%S"))
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as e:
            err = str(e)[:200]
            time.sleep(2 ** k)
    return dict(segment_id=r.segment_id, fits="", error=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rater", choices=list(RATERS), required=True)
    ap.add_argument("--max-cost", type=float, help="stop when this many USD are spent in this run")
    ap.add_argument("--limit", type=int, help="only the first N open rows (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    key = load_key()
    if not key:
        sys.exit("No key found. Put OPENROUTER_API_KEY=... in llm_run/.env (see .env.example).")
    rows = pd.read_csv(HERE / "input/rows_to_rate.csv", dtype={"segment_id": str})
    system = (HERE / "input/system_prompt.txt").read_text(encoding="utf-8")
    man = json.loads((HERE / "input/MANIFEST.json").read_text())
    if len(rows) != man["rows"] or sha("\n".join(rows.segment_id)) != man["ids_sha256"] or sha(system) != man["system_prompt_sha256"]:
        sys.exit("The input files differ from MANIFEST.json. Do not edit anything in input/. Get a fresh copy from the repository.")

    out = HERE / "out" / f"answers_{a.rater}.jsonl"
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {d["segment_id"] for d in map(json.loads, f) if d.get("fits") in ("yes", "no")}
    todo = rows[~rows.segment_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    if not len(todo):
        sys.exit(f"Nothing left to ask: all {len(rows)} rows have an answer for {a.rater}.")
    model = RATERS[a.rater]
    print(f"{a.rater} ({model}): {len(done)} rows done, asking {len(todo)} more with {a.workers} parallel requests")

    lock, n_ok, n_bad, cost, stop = threading.Lock(), 0, 0, 0.0, False
    session = requests.Session()
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(ask, session, key, r, system, model) for r in todo.itertuples()]
        for i, fu in enumerate(as_completed(futs), 1):
            if fu.cancelled():
                continue
            d = fu.result()
            with lock:
                f.write(json.dumps({k: v for k, v in d.items() if k != "stop"}, ensure_ascii=False) + "\n")
                f.flush()
            n_ok += d["fits"] in ("yes", "no")
            n_bad += d["fits"] not in ("yes", "no")
            cost += d.get("cost") or 0
            if d.get("stop"):
                print("  Credit is used up (402). Stopping. Add credit and run the same command again.")
                stop = True
            elif a.max_cost and cost >= a.max_cost:
                print(f"  Cost cap ${a.max_cost} reached. Stopping. Run the same command again to continue.")
                stop = True
            if stop:
                for g in futs:
                    g.cancel()
                break
            if i % 100 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} answered ({n_bad} failed), cost so far ${cost:.4f}", flush=True)
    total = len(done) + n_ok
    print(f"Run finished: {n_ok} new answers, {n_bad} failed, ${cost:.4f} spent. {total}/{len(rows)} rows answered for {a.rater}.")
    if total < len(rows):
        print("Not complete: run the same command again (failed rows are retried).")


if __name__ == "__main__":
    main()
