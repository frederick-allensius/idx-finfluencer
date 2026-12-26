# human_tasks/

The only human labels in the project. Two people, blind to each other and to the LLM's answers.

| Folder | What | Who |
|---|---|---|
| `topic_labels/` | label each of the topics (`label` column, taxonomy in `taxonomy.csv`); `final_labels.csv` holds the agreed labels | coders A (Moses) and B (Frederick) |
| `topic_verification/` | does the one-minute segment fit its topic? (`fits`: `ya`/`tidak`), 1,000 rows each | verifiers A (Moses) and B (Frederick) |

Agreement: `python src/analysis/05_label_agreement.py topics` and `... verify --run full`.
Which segment each row is: `results/verification/human_sample_key.csv`.
