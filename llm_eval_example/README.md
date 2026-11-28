# LLM Translation Example

This directory contains a minimal LLM translator that produces the translated
queries file consumed by `eval.run_eval`.

The example is deliberately separate from the evaluator:

```
dataset/{split}/{db}/query/{db}_{dialect}_queries.json
        |
        v
llm_eval_example  (this directory)
        |
        v
result/translated/{split}_{db}_{direction}_{model_short}_translated.json
        |
        v
python -m eval.run_eval
```

## Layout

The commands below assume the dataset and the result directory are siblings of
`source/`:

```
workspace/
├── source/
├── dataset/
└── result/
```

## Input

A JSON array in the format documented in the repository README:

```json
[
  {
    "query_id": 1,
    "difficulty": "easy",
    "sql": "SELECT * FROM ...",
    "database": "my_db",
    "dialect": "mysql"
  }
]
```

Each database has one source dialect, so only one query file exists per
database, for example `{db}_mysql_queries.json` or `{db}_oracle_queries.json`.

## Output

`result/translated/{split}_{db}_{direction}_{model_short}_translated.json`:

```json
[
  {
    "query_id": 1,
    "translated_sql": "SELECT ..."
  }
]
```

`query_id` is unique within the database, matching the dataset contract. A
sidecar `{...}_meta.json` records latency and error details.

## Usage

Fill in `config/llm_config.yaml` before running the example.

```bash
cd source

python -m llm_eval_example.run \
    --split dev \
    --database agricultural_climate_impact_assessment \
    --direction mysql2pg \
    --provider deepseek \
    --model deepseek-v4-flash \
    --dataset-dir ../dataset \
    --output-dir ../result/translated
```

Use the translated path printed by the previous command. The evaluator writes the report to the given path, so create the output directory first.

```bash
mkdir -p ../result/eval

python -m eval.run_eval \
    --source-queries ../dataset/dev/agricultural_climate_impact_assessment/query/agricultural_climate_impact_assessment_mysql_queries.json \
    --translated-queries ../result/translated/dev_agricultural_climate_impact_assessment_mysql2pg_ds-v4-flash-think_translated.json \
    --output ../result/eval/dev_agricultural_climate_impact_assessment_mysql2pg_ds-v4-flash-think_eval_results.json \
    --split dev \
    --dataset-dir ../dataset \
    --db-config config/database_sync.yaml
```

Use `--max-queries N` for a quick smoke test. This example performs one-shot
translation; execution feedback is left to the evaluator.
