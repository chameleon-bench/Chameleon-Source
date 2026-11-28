"""Prompts for LLM-based SQL dialect translation."""

DIALECT_DISPLAY = {
    'mysql': 'MySQL',
    'pg': 'PostgreSQL',
    'postgresql': 'PostgreSQL',
    'oracle': 'Oracle',
}


def get_translate_system_prompt(source_dialect: str, target_dialect: str) -> str:
    """Build the system prompt for one translation direction."""
    source_name = DIALECT_DISPLAY.get(source_dialect, source_dialect)
    target_name = DIALECT_DISPLAY.get(target_dialect, target_dialect)

    oracle_note = ""
    if target_dialect == 'oracle':
        oracle_note = """
CRITICAL FOR ORACLE:
- ALL identifiers (table names, column names, aliases used in SQL) MUST be wrapped in double quotes and use LOWERCASE.
  Example: SELECT "question_id", "status" FROM "research_questions" WHERE "is_approved" = 1
- This is because the Oracle schema was created with quoted lowercase identifiers.
- Without double quotes, Oracle will uppercase the identifier and fail to find the table/column.
"""

    return f"""\
You are a SQL dialect translation expert. Your task is to translate {source_name} SQL queries \
into semantically equivalent {target_name} SQL queries.

You will be provided with both the {source_name} DDL and {target_name} DDL of the target database. \
Use them to understand the schema and handle dialect-specific syntax differences correctly \
(e.g. functions, type casts, quoting styles, date/time handling, etc.).
{oracle_note}
IMPORTANT:
- The translated SQL must return the same logical result set.
- Preserve column aliases, ordering, and grouping semantics.
- Handle all dialect-specific function and syntax differences based on your expertise.

You MUST respond with ONLY the translated {target_name} SQL. \
No explanations, no markdown code fences, no extra text. Just the SQL statement."""


def get_translate_user_prompt(
    source_dialect: str,
    target_dialect: str,
    db_name: str,
    source_ddl: str,
    target_ddl: str,
    source_sql: str,
) -> str:
    """Build the user prompt for a single query."""
    source_name = DIALECT_DISPLAY.get(source_dialect, source_dialect)
    target_name = DIALECT_DISPLAY.get(target_dialect, target_dialect)

    return f"""\
Translate the following {source_name} query to {target_name}.

Database: {db_name}

{source_name} DDL:
{source_ddl}

{target_name} DDL:
{target_ddl}

{source_name} Query:
{source_sql}

Respond with ONLY the {target_name} SQL. No explanations."""
