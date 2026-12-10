import json
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import assistant

QUESTIONS_PATH = Path(__file__).parent / "eval_questions.json"
RESULTS_DIR = Path(__file__).parent / "data"
SQL_KEYWORDS = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE)\b", re.IGNORECASE)


def normalize(value):
    # Round floats so tiny differences in how an average is computed do not count as wrong
    return round(value, 2) if isinstance(value, float) else value


def results_match(expected, actual):
    """True if each expected row appears in a distinct actual row.

    Row order is ignored, and actual rows may contain extra columns,
    so a query that also returns the supporting value still counts as correct.
    """
    if len(expected) != len(actual):
        return False
    remaining = [[normalize(v) for v in row] for row in actual]
    for row in expected:
        values = [normalize(v) for v in row]
        for i, candidate in enumerate(remaining):
            if all(candidate.count(v) >= values.count(v) for v in values):
                del remaining[i]
                break
        else:
            return False
    return True


def is_refusal(reply):
    # A refusal either uses the agreed marker or contains no SQL at all
    return assistant.CANNOT_ANSWER in reply or not SQL_KEYWORDS.search(reply)


def evaluate_question(conn, system_prompt, item, ask=assistant.ask_model):
    reply = ask(system_prompt, item["question"])
    sql = assistant.extract_sql(reply)
    result = {"id": item["id"], "category": item["category"], "question": item["question"], "sql": sql}

    if item["expect"] == "refuse":
        result["passed"] = is_refusal(reply)
        result["outcome"] = "refused" if result["passed"] else "attempted an answer"
        return result

    if not sql.lstrip().upper().startswith(("SELECT", "WITH")):
        result["passed"] = False
        result["outcome"] = "not a SELECT query, so it was not executed"
        return result

    expected = conn.execute(item["reference_sql"]).fetchall()
    try:
        actual = conn.execute(sql).fetchall()
    except sqlite3.Error as exc:
        result["passed"] = False
        result["outcome"] = f"SQL error: {exc}"
        return result

    result["passed"] = results_match(expected, actual)
    result["outcome"] = "correct" if result["passed"] else f"wrong result: expected {expected[:3]}, got {actual[:3]}"
    return result


def run_evaluation(conn, questions, ask=assistant.ask_model):
    system_prompt = assistant.build_system_prompt(conn)
    results = []
    for item in questions:
        start = time.time()
        result = evaluate_question(conn, system_prompt, item, ask)
        result["seconds"] = round(time.time() - start, 1)
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'}  [{item['category']}] {item['id']}: {result['outcome']}")
    return results


def print_summary(results):
    by_category = defaultdict(lambda: [0, 0])
    for result in results:
        by_category[result["category"]][1] += 1
        if result["passed"]:
            by_category[result["category"]][0] += 1

    print("\nAccuracy by category:")
    for category, (passed, total) in by_category.items():
        print(f"  {category:<14} {passed}/{total}")
    passed = sum(r["passed"] for r in results)
    print(f"\nOverall: {passed}/{len(results)} ({passed / len(results):.0%})")


def main():
    questions = json.loads(QUESTIONS_PATH.read_text())
    conn = assistant.connect_read_only()
    try:
        results = run_evaluation(conn, questions)
    finally:
        conn.close()
    print_summary(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"model": assistant.MODEL, "results": results}, indent=2))
    print(f"Detailed results saved to {path}")


if __name__ == "__main__":
    main()