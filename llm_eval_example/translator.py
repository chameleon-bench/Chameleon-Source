"""Translate a source queries file with an LLM and write an eval-ready file."""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llm.client import LLMClient
from llm_eval_example.prompts import (
    DIALECT_DISPLAY,
    get_translate_system_prompt,
    get_translate_user_prompt,
)
from utils.logging_config import get_logger

logger = get_logger(__name__)

DIRECTIONS = {
    'mysql2pg': {'source': 'mysql', 'target': 'pg'},
    'pg2mysql': {'source': 'pg', 'target': 'mysql'},
    'mysql2oracle': {'source': 'mysql', 'target': 'oracle'},
    'oracle2mysql': {'source': 'oracle', 'target': 'mysql'},
    'pg2oracle': {'source': 'pg', 'target': 'oracle'},
    'oracle2pg': {'source': 'oracle', 'target': 'pg'},
}


def normalize_dialect(dialect: str) -> str:
    """Map dialect aliases to the names used by the dataset."""
    if dialect in ('pg', 'postgres', 'postgresql'):
        return 'pg'
    return dialect


def resolve_source_file(
    dataset_dir: str,
    split: str,
    db_name: str,
    source_dialect: str,
) -> Path:
    """Locate the source queries file for one database and dialect."""
    query_dir = Path(dataset_dir) / split / db_name / 'query'
    path = query_dir / f'{db_name}_{source_dialect}_queries.json'
    if path.exists():
        return path

    available = sorted(query_dir.glob(f'{db_name}_*_queries.json'))
    if not available:
        raise FileNotFoundError(
            f"No query file found in {query_dir}. "
            f"Check --dataset-dir and --split."
        )

    dialects = []
    for item in available:
        suffix = item.stem[len(db_name) + 1:-len('_queries')]
        dialects.append(suffix)

    raise FileNotFoundError(
        f"Database {db_name} has no {source_dialect} queries. "
        f"Available dialects: {', '.join(dialects)}. "
        f"Use a matching --direction or pass --source-queries explicitly."
    )


def load_ddl(dataset_dir: str, split: str, db_name: str, dialect: str) -> str:
    """Load the DDL text for one database and dialect."""
    path = (
        Path(dataset_dir) / split / db_name / 'schema'
        / f'{db_name}_schema_{dialect}.sql'
    )
    if not path.exists():
        raise FileNotFoundError(f"Schema file not found: {path}")
    return path.read_text(encoding='utf-8')


def load_source_queries(
    source_file: str,
    max_queries: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load a source queries file in the format documented in the README.

    query_id must be unique within the file. The dataset guarantees this.
    """
    with open(source_file, 'r', encoding='utf-8') as f:
        queries = json.load(f)

    if not isinstance(queries, list) or not queries:
        raise ValueError(f"Source queries file must be a non-empty JSON array: {source_file}")

    if max_queries is not None:
        queries = queries[:max_queries]

    return queries


def _strip_code_fence(text: str) -> str:
    """Remove a markdown code fence if the model added one."""
    text = text.strip()
    if not text.startswith('```'):
        return text

    match = re.search(
        r'```(?:sql|mysql|postgresql|pg|oracle)?\s*\n?(.*?)\n?\s*```',
        text,
        re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else text


class LLMTranslator:
    """Translate SQL queries from one dialect to another with an LLM."""

    def __init__(
        self,
        llm_client: LLMClient,
        db_name: str,
        direction: str,
        source_ddl: str,
        target_ddl: str,
        temperature: float = 0.0,
    ):
        if direction not in DIRECTIONS:
            raise ValueError(f"Unsupported direction: {direction}")

        self.llm_client = llm_client
        self.db_name = db_name
        self.direction = direction
        self.source_dialect = DIRECTIONS[direction]['source']
        self.target_dialect = DIRECTIONS[direction]['target']
        self.source_name = DIALECT_DISPLAY.get(self.source_dialect, self.source_dialect)
        self.target_name = DIALECT_DISPLAY.get(self.target_dialect, self.target_dialect)
        self.source_ddl = source_ddl
        self.target_ddl = target_ddl
        self.temperature = temperature
        self.system_prompt = get_translate_system_prompt(
            self.source_dialect, self.target_dialect
        )

    def translate_sql(self, source_sql: str) -> Tuple[str, float]:
        """Translate one SQL statement. Returns (target_sql, latency)."""
        user_prompt = get_translate_user_prompt(
            source_dialect=self.source_dialect,
            target_dialect=self.target_dialect,
            db_name=self.db_name,
            source_ddl=self.source_ddl,
            target_ddl=self.target_ddl,
            source_sql=source_sql,
        )
        response = self.llm_client.complete(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            temperature=self.temperature,
            save_response=False,
        )
        return _strip_code_fence(response.content or ''), response.latency

    def translate_one(self, query: Dict[str, Any], index: int) -> Dict[str, Any]:
        """Translate one source query."""
        result = {
            'query_id': query.get('query_id'),
            'difficulty': query.get('difficulty'),
            'latency': 0.0,
            'error': '',
            'translated_sql': '',
            '_index': index,
        }

        try:
            target_sql, latency = self.translate_sql(query['sql'])
            result['latency'] = latency
            if not target_sql:
                result['error'] = 'Empty translation'
            else:
                result['translated_sql'] = target_sql
        except Exception as exc:
            result['error'] = str(exc)[:500]
            logger.error(
                "[query_id=%s, %s] translation failed: %s",
                result['query_id'], result['difficulty'], result['error'],
            )

        return result

    def translate_all(
        self,
        queries: List[Dict[str, Any]],
        max_workers: int = 4,
    ) -> List[Dict[str, Any]]:
        """Translate all queries in parallel and return results in file order."""
        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self.translate_one, query, index): query
                for index, query in enumerate(queries, 1)
            }
            for future in as_completed(futures):
                results.append(future.result())

        results.sort(key=lambda item: item['_index'])
        return results


def write_translated(results: List[Dict[str, Any]], output_file: Path) -> None:
    """Write the eval-ready translated queries file."""
    records = [
        {
            'query_id': item['query_id'],
            'translated_sql': item['translated_sql'],
        }
        for item in results
    ]
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def write_meta(
    results: List[Dict[str, Any]],
    meta_file: Path,
    metadata: Dict[str, Any],
) -> None:
    """Write per-query latency and error details next to the translated file."""
    payload = {
        'metadata': metadata,
        'results': [
            {
                'query_id': item['query_id'],
                'difficulty': item['difficulty'],
                'latency': item['latency'],
                'error': item['error'],
            }
            for item in results
        ],
    }
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + '\n',
        encoding='utf-8',
    )
