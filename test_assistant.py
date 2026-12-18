import sqlite3

import pytest

import assistant

SUMMARY = "Miami had the most precipitation, with 5.0 mm."


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE daily_weather (city TEXT, date TEXT, temp_max_c REAL, temp_min_c REAL, precipitation_mm REAL, fetched_at TEXT)"
    )
    connection.executemany(
        "INSERT INTO daily_weather VALUES (?, ?, ?, ?, ?, 'ts')",
        [
            ("Miami", "2026-10-01", 30.0, 24.0, 5.0),
            ("Miami", "2026-10-02", 31.0, 25.0, 0.0),
            ("Denver", "2026-10-01", 20.0, 5.0, 0.0),
        ],
    )
    yield connection
    connection.close()


def reply_with(sql):
    return f"```sql\n{sql}\n```"


def fake_model(sql_reply, calls=None):
    """Stand-in for the model: returns a fixed summary for the answer step, otherwise the given SQL reply."""
    def ask(system_prompt, question):
        if calls is not None:
            calls.append((system_prompt, question))
        if system_prompt.startswith("You write a short answer"):
            return SUMMARY
        return sql_reply
    return ask


def row_count(conn):
    return conn.execute("SELECT COUNT(*) FROM daily_weather").fetchone()[0]


# run_query

def test_run_query_returns_columns_and_rows(conn):
    sql = "SELECT city, SUM(precipitation_mm) AS total FROM daily_weather GROUP BY city ORDER BY total DESC"
    columns, rows, truncated = assistant.run_query(conn, sql)
    assert columns == ["city", "total"]
    assert rows == [("Miami", 5.0), ("Denver", 0.0)]
    assert not truncated


def test_run_query_limits_rows(conn):
    columns, rows, truncated = assistant.run_query(conn, "SELECT city FROM daily_weather", max_rows=2)
    assert len(rows) == 2
    assert truncated


def test_run_query_stops_a_runaway_query(conn):
    # A recursive query that never ends; it is a valid SELECT, so only the time limit can stop it
    runaway = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
    with pytest.raises(sqlite3.OperationalError):
        assistant.run_query(conn, runaway, timeout_seconds=0.2)


def test_has_data_treats_nulls_as_missing_but_zero_as_data():
    assert not assistant.has_data([])
    assert not assistant.has_data([(None,)])
    # A count of zero is a real answer, not missing data
    assert assistant.has_data([(0,)])


# answer_question

def test_answer_summarizes_query_results(conn):
    calls = []
    sql = "SELECT city, SUM(precipitation_mm) AS total FROM daily_weather GROUP BY city ORDER BY total DESC LIMIT 1"
    result = assistant.answer_question(conn, "Which city was wettest?", fake_model(reply_with(sql), calls))
    assert result["status"] == "ok"
    assert result["answer"] == SUMMARY
    # The answer step received the actual query results
    assert "Miami | 5.0" in calls[-1][1]


def test_refused_question_gets_an_explanation(conn):
    result = assistant.answer_question(conn, "What was the humidity?", fake_model(assistant.CANNOT_ANSWER))
    assert result["status"] == "refused"
    assert "Denver, Miami" in result["answer"]


def test_modifying_query_is_never_run(conn):
    sql = "DELETE FROM daily_weather WHERE city = 'Miami'"
    result = assistant.answer_question(conn, "Delete Miami.", fake_model(reply_with(sql)))
    assert result["status"] == "rejected"
    assert row_count(conn) == 3


def test_failed_query_reports_an_error(conn):
    result = assistant.answer_question(conn, "What was the humidity?", fake_model(reply_with("SELECT humidity FROM daily_weather")))
    assert result["status"] == "error"


def test_empty_result_is_reported_without_asking_the_model(conn):
    calls = []
    sql = "SELECT SUM(precipitation_mm) FROM daily_weather WHERE city = 'Boston'"
    result = assistant.answer_question(conn, "How much rain fell in Boston?", fake_model(reply_with(sql), calls))
    assert result["status"] == "no_data"
    # Only the SQL generation call was made; the answer step was skipped
    assert len(calls) == 1