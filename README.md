# Chameleon: A Large-scale Benchmark for SQL Dialect Translation via Divergence-Driven LLM Synthesis

## Overview

**Chameleon** is a large-scale benchmark for evaluating SQL dialect translation across MySQL, PostgreSQL, and Oracle. It is constructed through a divergence-driven synthesis framework that systematically mines over 500 cross-dialect divergences and derives their stage-specific requirements on schema construction, data population, and query synthesis.

The benchmark comprises:

- **1,200** cross-domain databases with cross-engine equivalent schemas and data
- **100K+** execution-validated queries across four difficulty levels (easy, medium, hard, extra)
- **6** translation directions among three database engines
- Standardized **train/dev/test** split (1,000 / 100 / 100 databases) for reproducible evaluation

This repository provides the evaluation toolkit and the synthesis pipelines. The evaluation toolkit is the primary entry point for measuring translation quality. `llm_eval_example/` is a reference translator that shows how to produce translated queries with an LLM for the evaluator. It is a usage example, not part of the evaluation protocol.

## Repository Structure

```
source/
├── eval/                 # Evaluation toolkit (ES / EM metrics)
├── llm_eval_example/     # Reference LLM translator (example, not an evaluator)
├── llm/                  # Unified LLM client supporting multiple providers
├── schema_synthesis/     # Divergence-driven schema construction pipeline
├── data_synthesis/       # Constraint-aware data population pipeline
├── query_synthesis/      # Divergence-guided query synthesis pipeline
├── utils/                # Database utilities and logging
├── config/               # Configuration files (database, LLM, synthesis)
├── data/                 # Dialect divergence inventory and knowledge bases
└── requirements.txt      # Python dependencies
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Database Connections

Edit `config/database_sync.yaml` with your MySQL, PostgreSQL, and Oracle connection details:

```yaml
database:
  mysql:
    host: YOUR_MYSQL_HOST
    port: 3306
    user: root
    password: YOUR_MYSQL_PASSWORD
  postgresql:
    host: YOUR_PG_HOST
    port: 5432
    user: postgres
    password: YOUR_PG_PASSWORD
  oracle:
    host: YOUR_ORACLE_HOST
    port: 1521
    user: system
    password: YOUR_ORACLE_PASSWORD
    service_name: XE
    import_password: "YOUR_ORACLE_USER_PASSWORD"
```

For Oracle, each database uses a dedicated schema user. Set `import_password` to the password assigned to those users. The user name is the uppercase database name truncated to 30 characters.

Do not commit a filled-in `database_sync.yaml`. Keep real credentials in a local, untracked configuration file or in environment variables.

### 3. Place the Dataset

Download the dataset from the [project page](https://chameleon-bench.github.io/Chameleon/) and extract it next to `source/`:

```
workspace/
├── source/
├── dataset/
│   ├── train/
│   └── dev/
└── result/          # created by the LLM example
```

Each split contains one directory per database. A database directory has three subdirectories:

```
dataset/dev/<db_name>/
├── schema/          # <db_name>_schema_mysql.sql, <db_name>_schema_pg.sql, <db_name>_schema_oracle.sql
├── data/            # <db_name>_data_mysql.sql, <db_name>_data_pg.sql, <db_name>_data_oracle.sql
└── query/           # <db_name>_<dialect>_queries.json
```

Each database is assigned exactly one source dialect, so its `query/` directory contains one query file. Import the schema and data into the corresponding engines:

```bash
# MySQL
mysql -u root -p < dataset/dev/<db_name>/schema/<db_name>_schema_mysql.sql
mysql -u root -p <db_name> < dataset/dev/<db_name>/data/<db_name>_data_mysql.sql

# PostgreSQL
psql -U postgres -d <db_name> -f dataset/dev/<db_name>/schema/<db_name>_schema_pg.sql
psql -U postgres -d <db_name> -f dataset/dev/<db_name>/data/<db_name>_data_pg.sql

# Oracle
sqlplus system/<password>@<host>:1521/XE @ dataset/dev/<db_name>/schema/<db_name>_schema_oracle.sql
sqlplus <db_name_upper>/<password>@<host>:1521/XE @ dataset/dev/<db_name>/data/<db_name>_data_oracle.sql
```

The evaluator only needs the database configuration and the dataset. The LLM configuration is required only by `llm_eval_example/`; see that directory's README for details.

## Evaluation

The evaluation toolkit measures translation quality with two metrics:

- **Execution Success (ES):** the percentage of translated SQL queries that execute successfully on the target engine.
- **Execution Match (EM):** the percentage of translated SQL queries whose result sets match the source query's results.

### Inputs

The evaluator takes two JSON files.

**Source queries file**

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

**Translated queries file**

```json
[
  {
    "query_id": 1,
    "translated_sql": "SELECT * FROM ..."
  }
]
```

`query_id` is unique within a database and is used to pair a source query with its translation. A translated file contains exactly one database. Its name must include the translation direction because the evaluator infers the target dialect from it, for example `dev_<db>_mysql2pg_<model_short>_translated.json`.

### Running the Evaluator

```bash
mkdir -p ../result/eval

python -m eval.run_eval \
    --source-queries ../dataset/dev/<db_name>/query/<db_name>_mysql_queries.json \
    --translated-queries ../result/translated/dev_<db_name>_mysql2pg_<model_short>_translated.json \
    --output ../result/eval/dev_<db_name>_mysql2pg_<model_short>_eval_results.json \
    --split dev \
    --dataset-dir ../dataset \
    --db-config config/database_sync.yaml
```

`--source-queries` and `--translated-queries` are required. `--split` and `--dataset-dir` locate the schema files. `--db-config` supplies the database connections. The output directory must exist.

### Output

The output file contains a `report` object and a `results` array. The headline metrics are:

- `report.execution_score`: Execution Success (ES).
- `report.execution_match`: Execution Match (EM).

Additional fields include `report.by_difficulty`, `report.by_database`, and `report.failures_sample`. Each entry in `results` records the source SQL, translated SQL, execution status, and comparison details.

## LLM Translation Example

`llm_eval_example/` is a reference translator, not part of the evaluator. It reads a source query file in the benchmark format, calls an LLM, and writes a translated query file that `eval.run_eval` can score.

Before running it, fill in the API key and model configuration in `config/llm_config.yaml`.

The example below assumes a MySQL-assigned database in the dev split. The full pipeline is:

```
dataset/dev/<db_name>/query/<db_name>_mysql_queries.json
        |
        v
llm_eval_example
        |
        v
result/translated/dev_<db_name>_mysql2pg_<model_short>_translated.json
        |
        v
eval.run_eval
        |
        v
result/eval/dev_<db_name>_mysql2pg_<model_short>_eval_results.json
```

### Step 1. Translate

```bash
python -m llm_eval_example.run \
    --split dev \
    --database <db_name> \
    --direction mysql2pg \
    --provider deepseek \
    --model deepseek-v4-flash \
    --dataset-dir ../dataset \
    --output-dir ../result/translated
```

The command reads `dataset/dev/<db_name>/query/<db_name>_mysql_queries.json` and writes `result/translated/dev_<db_name>_mysql2pg_<model_short>_translated.json`. It prints the exact path. The translated file has the form:

```json
[
  {
    "query_id": 1,
    "translated_sql": "SELECT ..."
  }
]
```

### Step 2. Evaluate

```bash
mkdir -p ../result/eval

python -m eval.run_eval \
    --source-queries ../dataset/dev/<db_name>/query/<db_name>_mysql_queries.json \
    --translated-queries ../result/translated/dev_<db_name>_mysql2pg_<model_short>_translated.json \
    --output ../result/eval/dev_<db_name>_mysql2pg_<model_short>_eval_results.json \
    --split dev \
    --dataset-dir ../dataset \
    --db-config config/database_sync.yaml
```

### Step 3. Read the scores

`report.execution_score` is ES, and `report.execution_match` is EM. The `results` array contains the per-query details.

The direction must match the database's assigned source dialect. The example performs one-shot translation and does not use execution feedback. See `llm_eval_example/README.md` for additional examples.

## Dataset

The Chameleon dataset is available for download from the [project page](https://chameleon-bench.github.io/Chameleon/). It includes:

- **Schema files:** tri-dialect DDL (MySQL, PostgreSQL, Oracle) for each database
- **Data files:** tri-dialect INSERT scripts for each database
- **Query files:** execution-validated SQL queries with difficulty labels
- **Dialect assignment:** per-database dialect allocation for query synthesis

The train and dev splits are publicly available. The test split is withheld to prevent contamination.

## Experiment Results

Full experiment results across all models, translation directions, and databases are available at the [online viewer](http://8.135.4.245:8888/viewer.html).

## Citation

If you use Chameleon in your research, please cite:

```bibtex
@inproceedings{chameleon2026,
  title     = {Chameleon: A Large-scale Benchmark for SQL Dialect Translation via Divergence-Driven LLM Synthesis},
  author    = {Anonymous},
  booktitle = {Proceedings of the International Conference on Very Large Data Bases (VLDB)},
  year      = {2026},
  note      = {Anonymous submission}
}
```

## License

This project is released under the MIT License.
