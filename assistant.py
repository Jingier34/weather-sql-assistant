import re
import sqlite3
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5-coder:3b"
# The database built by the weather-pipeline project, next to this project folder
DB_PATH = Path(__file__).resolve().parent.parent / "weather-pipeline" / "data" / "weather.db"
CANNOT_ANSWER = "CANNOT_ANSWER"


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


def build_system_prompt(conn):
    cities = ", ".join(row[0] for row in conn.execute("SELECT DISTINCT city FROM daily_weather ORDER BY city"))
    return f"""You are a SQLite expert. Write one SQLite SELECT query that answers the user's question
using only the tables below. Return only the SQL inside a ```sql code block, with no explanation.

Schema:
{describe_schema(conn)}

Notes:
- daily_weather has one row per city per day. Dates are TEXT in YYYY-MM-DD format.
- Temperatures are in degrees Celsius and precipitation is in millimeters.
- Valid city names: {cities}."""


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


def extract_sql(text):
    # Take the contents of the first code block, or the whole reply if there is none
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()