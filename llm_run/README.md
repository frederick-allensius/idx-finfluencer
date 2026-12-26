# llm_run: the two AI raters

This folder holds the package that ran the two language models on the 13,764 segments of the segment-fit check
(does the segment fit its assigned topic? yes or no). The answers are in `results/verification/deepseek/answers.jsonl` and
`results/verification/gemma/answers.jsonl`.

| File | Purpose |
|---|---|
| `run_llm.py` | reads `input/`, writes `out/answers_<rater>.jsonl`; resumable, with a cost limit (`--max-cost`) |
| `input/rows_to_rate.csv` | the 13,764 segments (`segment_id`, `topic`, `text`) |
| `input/system_prompt.txt` | the instructions both models receive (topic list and rule) |
| `input/MANIFEST.json` | row count and hashes; the script stops if the input changed |

## Run
```
pip install -r requirements.txt
cp .env.example .env          # put an OpenRouter key after OPENROUTER_API_KEY=
python run_llm.py --rater deepseek --max-cost 5
python run_llm.py --rater gemma --max-cost 11
```
Models: `deepseek/deepseek-v4.1-flash-1017` and `google/gemma-4-31b-it`, temperature 0 where the provider accepts it. Cost: about US$4 and US$10.
Run a command again until it prints `13764/13764 rows answered`; a second run retries only the failed rows.
