import re
import sqlite3
import time
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5-coder:3b"
# The database built by the weather-pipeline project, next to this project folder
DB_PATH = Path(__file__).resolve().parent.parent / "weather-pipeline" / "data" / "weather.db"
CANNOT_ANSWER = "CANNOT_ANSWER"
DEFAULT_PROMPT_VERSION = "v2"
QUERY_TIMEOUT_SECONDS = 5
MAX_RESULT_ROWS = 100

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b", re.IGNORECASE
)
NOW_LITERAL = re.compile(r"(['\"])now\1", re.IGNORECASE)
CURRENT_DATE_KEYWORD = re.compile(r"\bCURRENT_(DATE|TIMESTAMP)\b", re.IGNORECASE)


def connect_read_only(path=DB_PATH):
    # Open the database in read-only mode, so no generated query can modify it
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def describe_schema(conn):
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    )]
    lines = []
    for table in tables:
        columns = conn.execute(f"PRAGMA table_info({table})").fetchall()
        lines.append(f"{table}({', '.join(f'{col[1]} {col[2]}' for col in columns)})")
    return "\n".join(lines)


def list_cities(conn):
    return ", ".join(row[0] for row in conn.execute("SELECT DISTINCT city FROM daily_weather ORDER BY city"))


def data_date_range(conn):
    return conn.execute("SELECT MIN(date), MAX(date) FROM daily_weather").fetchone()


def build_prompt_v1(conn):
    """Baseline prompt, kept unchanged so later versions can be compared against it."""
    return f"""You are a SQLite expert. Write one SQLite SELECT query that answers the user's question
using only the tables below. Return only the SQL inside a ```sql code block, with no explanation.

Schema:
{describe_schema(conn)}

Notes:
- daily_weather has one row per city per day. Dates are TEXT in YYYY-MM-DD format.
- Temperatures are in degrees Celsius and precipitation is in millimeters.
- Valid city names: {list_cities(conn)}."""


def build_prompt_v2(conn):
    first_date, last_date = data_date_range(conn)
    return f"""You are a SQLite expert answering questions about weather data. Write one SQLite SELECT query
that answers the user's question. Return only the SQL inside a ```sql code block, with no explanation.

Schema:
{describe_schema(conn)}

Facts about the data:
- daily_weather has one row per city per day. Dates are TEXT in YYYY-MM-DD format.
- Temperatures are in degrees Celsius and precipitation is in millimeters.
- Data exists only for these cities: {list_cities(conn)}.
- The data covers {first_date} to {last_date}. Interpret words such as "recent" or "last N days"
  relative to {last_date}, not today's date.

Rules:
- Use only the columns in the schema. Never use one measurement as a stand-in for another.
- Reply with exactly {CANNOT_ANSWER} and nothing else if the question asks for information the
  schema does not contain, asks about a city not listed above, or asks to change, add, or delete data.
- Return the values that support the answer, not only names.

Example of comparing two periods, using one subquery per period:
Question: How much warmer was the average daily high in Denver in September 2026 than in October 2026?
SQL: SELECT
  (SELECT AVG(temp_max_c) FROM daily_weather WHERE city = 'Denver' AND date BETWEEN '2026-09-01' AND '2026-09-30')
  - (SELECT AVG(temp_max_c) FROM daily_weather WHERE city = 'Denver' AND date BETWEEN '2026-10-01' AND '2026-10-31')
  AS difference_c"""


PROMPT_BUILDERS = {"v1": build_prompt_v1, "v2": build_prompt_v2}


def build_system_prompt(conn, version=DEFAULT_PROMPT_VERSION):
    return PROMPT_BUILDERS[version](conn)


def build_answerability_prompt(conn):
    first_date, last_date = data_date_range(conn)
    return f"""You decide whether a question can be answered using only the data described below.

Schema:
{describe_schema(conn)}

The data contains daily maximum temperature, minimum temperature, and precipitation for these
cities only: {list_cities(conn)}, from {first_date} to {last_date}. It contains no other measurements.

Reply with exactly YES if the question can be answered by reading this data.
Reply with exactly NO if it needs a measurement or a city that is not in the data,
or if it asks to change, add, or delete data."""


def ask_model(system_prompt, question):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            "stream": False,
            # Temperature 0 makes the output as deterministic as possible
            "options": {"temperature": 0},
            # Unload the model from memory as soon as it has answered
            "keep_alive": 0,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def is_answerable(conn, question, ask=ask_model):
    # Only a clear NO counts as unanswerable; anything unclear proceeds, since the validator still guards execution
    reply = ask(build_answerability_prompt(conn), question)
    return not reply.strip().upper().startswith("NO")


def extract_sql(text):
    # Take the contents of the first code block, or the whole reply if there is none
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def anchor_relative_dates(sql, last_date):
    """Replace references to the current date with the latest date in the data.

    The archive data lags behind today, so "recent" must be measured from the newest data.
    The model often uses 'now' even when told not to, so this is enforced in code.
    """
    sql = NOW_LITERAL.sub(f"'{last_date}'", sql)
    return CURRENT_DATE_KEYWORD.sub(f"'{last_date}'", sql)


def validate_sql(sql):
    """Return None if the query is a single read-only SELECT, otherwise the reason it was rejected.

    This is deliberately strict: a semicolon or a keyword such as UPDATE inside a string
    literal is also rejected. Wrongly rejecting a rare safe query is better than running
    an unsafe one.
    """
    statement = sql.strip().rstrip(";").strip()
    if not statement:
        return "empty query"
    if ";" in statement:
        return "multiple statements are not allowed"
    if not statement.upper().startswith(("SELECT", "WITH")):
        return "only SELECT queries are allowed"
    if FORBIDDEN_KEYWORDS.search(statement):
        return "query contains a forbidden keyword"
    return None


# The answerability check is off by default: in evaluation it refused four answerable questions to catch one
def generate_sql(conn, question, ask=ask_model, prompt_version=DEFAULT_PROMPT_VERSION, check_answerability=False):
    """Optional answerability check, then SQL generation, date anchoring, and validation.

    Returns a dict whose status is "refused", "rejected", or "ok".
    """
    if check_answerability and not is_answerable(conn, question, ask):
        return {"status": "refused", "reason": "answerability check said no", "reply": "", "sql": ""}

    reply = ask(build_system_prompt(conn, prompt_version), question)
    if CANNOT_ANSWER in reply:
        return {"status": "refused", "reason": "the model declined", "reply": reply, "sql": ""}

    _, last_date = data_date_range(conn)
    sql = anchor_relative_dates(extract_sql(reply), last_date)
    reason = validate_sql(sql)
    if reason:
        return {"status": "rejected", "reason": reason, "reply": reply, "sql": sql}
    return {"status": "ok", "reason": None, "reply": reply, "sql": sql}


def run_query(conn, sql, timeout_seconds=QUERY_TIMEOUT_SECONDS, max_rows=MAX_RESULT_ROWS):
    """Run a validated query with a time limit. Returns column names, rows, and whether rows were cut off."""
    deadline = time.monotonic() + timeout_seconds
    # SQLite calls this handler while the query runs; returning a non-zero value aborts it
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    try:
        cursor = conn.execute(sql)
        columns = [description[0] for description in cursor.description]
        rows = cursor.fetchmany(max_rows + 1)
    finally:
        conn.set_progress_handler(None, 1000)
    return columns, rows[:max_rows], len(rows) > max_rows


def build_answer_prompt():
    return """You write a short answer to a question about weather data, using only the query results provided.
Answer in one or two plain sentences. Give temperatures in degrees Celsius and precipitation in millimeters,
rounded to one decimal place. Do not add any information that is not in the results."""


def format_results(columns, rows, limit=20):
    lines = [" | ".join(columns)]
    lines += [" | ".join(str(value) for value in row) for row in rows[:limit]]
    return "\n".join(lines)


def has_data(rows):
    return any(value is not None for row in rows for value in row)


def answer_question(conn, question, ask=ask_model, prompt_version=DEFAULT_PROMPT_VERSION, check_answerability=False):
    """Full pipeline: generate and check SQL, run it with a time limit, and explain the result in plain language.

    Returns a dict with a status ("ok", "refused", "rejected", "error", or "no_data"),
    the answer text, the SQL, and the result columns and rows.
    """
    generated = generate_sql(conn, question, ask, prompt_version, check_answerability)
    result = {"status": generated["status"], "sql": generated["sql"], "columns": [], "rows": [], "truncated": False}

    if generated["status"] == "refused":
        result["answer"] = (
            f"I can only answer questions about daily high and low temperatures and precipitation "
            f"for {list_cities(conn)}, and I can't change the data."
        )
        return result
    if generated["status"] == "rejected":
        result["answer"] = f"I couldn't run a safe query for that ({generated['reason']}). I can only read the data."
        return result

    try:
        columns, rows, truncated = run_query(conn, generated["sql"])
    except sqlite3.Error as exc:
        result.update(status="error", answer=f"The generated query failed to run ({exc}). Try rephrasing the question.")
        return result

    result.update(columns=columns, rows=rows, truncated=truncated)
    if not has_data(rows):
        # Empty or all-null results are reported directly, so the model has no chance to invent an answer
        result.update(status="no_data", answer="The query found no data for that question. "
                                               "The city or time period may not be in the data.")
        return result

    summary = ask(build_answer_prompt(), f"Question: {question}\n\nQuery results:\n{format_results(columns, rows)}")
    result["answer"] = summary.strip()
    return result