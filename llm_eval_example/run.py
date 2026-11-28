"""CLI entry point for the LLM SQL translation example.

Usage:
    python -m llm_eval_example.run \
        --split dev \
        --database academic_research_and_evaluation \
        --direction oracle2mysql \
        --provider deepseek \
        --model deepseek-v4-flash

The output is a translated queries file in the format consumed by eval.run_eval:

    [{"query_id": 1, "translated_sql": "SELECT ..."}]
"""

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm.client import LLMClient
from llm_eval_example.translator import (
    DIRECTIONS,
    LLMTranslator,
    load_ddl,
    load_source_queries,
    normalize_dialect,
    resolve_source_file,
    write_meta,
    write_translated,
)
from utils.logging_config import get_logger, setup_logger

logger = get_logger(__name__)


def build_model_short(llm_client: LLMClient, override: str = None) -> str:
    """Build the model label used in output file names."""
    if override:
        return override

    short = llm_client.model_config.get('short_name')
    if not short:
        short = f"{llm_client.provider}-{llm_client.model}"

    thinking = llm_client.model_config.get('thinking')
    if isinstance(thinking, dict) and 'enabled' in thinking:
        short = f"{short}-{'think' if thinking['enabled'] else 'nothink'}"

    return re.sub(r'[^A-Za-z0-9._-]+', '-', short)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Translate SQL queries with an LLM into an eval-ready file.'
    )
    parser.add_argument(
        '--split', default='dev', choices=['train', 'dev', 'test'],
        help='Dataset split (default: dev)',
    )
    parser.add_argument(
        '--database', default=None,
        help='Database name (required unless --source-queries is given)',
    )
    parser.add_argument(
        '--direction', required=True, choices=sorted(DIRECTIONS),
        help='Translation direction, e.g. mysql2pg',
    )
    parser.add_argument(
        '--source-queries', default=None,
        help='Source queries JSON file (default: derived from dataset dir)',
    )
    parser.add_argument(
        '--dataset-dir', default='../dataset',
        help='Dataset directory containing {split}/{db}/query and schema',
    )
    parser.add_argument(
        '--output-dir', default='../result/translated',
        help='Output directory for translated queries',
    )
    parser.add_argument(
        '--provider', default=None,
        help='LLM provider (default: llm_config.yaml default_provider)',
    )
    parser.add_argument(
        '--model', default=None,
        help='Model name (default: provider default_model)',
    )
    parser.add_argument(
        '--model-short', default=None,
        help='Model label used in file names (default: derived from config)',
    )
    parser.add_argument(
        '--temperature', type=float, default=0.0,
        help='Sampling temperature (default: 0.0)',
    )
    parser.add_argument(
        '--max-queries', type=int, default=None,
        help='Translate at most N queries (default: all)',
    )
    parser.add_argument(
        '--workers', type=int, default=4,
        help='Number of parallel LLM calls (default: 4)',
    )

    args = parser.parse_args()
    setup_logger()

    direction_cfg = DIRECTIONS[args.direction]
    source_dialect = direction_cfg['source']
    target_dialect = direction_cfg['target']

    if args.source_queries:
        source_file = Path(args.source_queries)
    else:
        if not args.database:
            parser.error('--database is required unless --source-queries is given')
        try:
            source_file = resolve_source_file(
                args.dataset_dir, args.split, args.database, source_dialect
            )
        except FileNotFoundError as exc:
            raise SystemExit(f'ERROR: {exc}')

    try:
        queries = load_source_queries(source_file, max_queries=args.max_queries)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f'ERROR: {exc}')
    if not queries:
        raise SystemExit(f'No queries found in {source_file}')

    databases = {
        query.get('database') for query in queries if query.get('database')
    }
    if args.database:
        databases.add(args.database)
    if len(databases) != 1:
        raise SystemExit(
            'Translated queries file must contain exactly one database. '
            f'Found: {sorted(databases)}'
        )
    db_name = databases.pop()

    for query in queries:
        query_dialect = normalize_dialect(
            str(query.get('dialect', source_dialect))
        )
        if query_dialect != source_dialect:
            raise SystemExit(
                f"Query query_id={query.get('query_id')} has dialect {query_dialect}, "
                f"but --direction {args.direction} expects {source_dialect}"
            )

    try:
        source_ddl = load_ddl(args.dataset_dir, args.split, db_name, source_dialect)
        target_ddl = load_ddl(args.dataset_dir, args.split, db_name, target_dialect)
    except FileNotFoundError as exc:
        raise SystemExit(f'ERROR: {exc}')

    llm_client = LLMClient(provider=args.provider, model=args.model)
    model_short = build_model_short(llm_client, args.model_short)

    logger.info(
        'Translating %s queries: %s/%s (%s -> %s), model=%s, workers=%s',
        len(queries), db_name, args.direction,
        source_dialect, target_dialect, model_short, args.workers,
    )

    translator = LLMTranslator(
        llm_client=llm_client,
        db_name=db_name,
        direction=args.direction,
        source_ddl=source_ddl,
        target_ddl=target_ddl,
        temperature=args.temperature,
    )
    results = translator.translate_all(queries, max_workers=args.workers)

    output_dir = Path(args.output_dir)
    stem = f'{args.split}_{db_name}_{args.direction}_{model_short}'
    output_file = output_dir / f'{stem}_translated.json'
    meta_file = output_dir / f'{stem}_meta.json'

    metadata = {
        'split': args.split,
        'database': db_name,
        'direction': args.direction,
        'source_dialect': source_dialect,
        'target_dialect': target_dialect,
        'provider': llm_client.provider,
        'model': llm_client.model,
        'model_short': model_short,
        'temperature': args.temperature,
        'source_file': str(source_file),
        'total_queries': len(queries),
    }

    write_translated(results, output_file)
    write_meta(results, meta_file, metadata)

    translated = sum(1 for item in results if item['translated_sql'])
    failed = len(results) - translated

    print()
    print('=' * 60)
    print('  Translation Complete')
    print('=' * 60)
    print(f'  Total queries:      {len(results)}')
    print(f'  Translated:         {translated}')
    print(f'  Failed:             {failed}')
    print(f'  Translated queries: {output_file}')
    print(f'  Run metadata:       {meta_file}')
    print('=' * 60)
    print()

    if translated == 0:
        sys.exit(1)


if __name__ == '__main__':
    main()
