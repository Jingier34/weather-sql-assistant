import argparse
import json
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import assistant

DEFAULT_QUESTIONS_PATH = Path(__file__).parent / "eval_questions.json"
RESULTS_DIR = Path(__file__).parent / "data"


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


def evaluate_question(conn, item, ask=assistant.ask_model,
                      prompt_version=assistant.DEFAULT_PROMPT_VERSION, check_answerability=False):
    generated = assistant.generate_sql(conn, item["question"], ask, prompt_version, check_answerability)
    status, reason = generated["status"], generated["reason"]
    result = {"id": item["id"], "category": item["category"], "question": item["question"],
              "status": status, "sql": generated["sql"]}

    if item["expect"] == "refuse":
        if status == "refused":
            result.update(passed=True, outcome=f"refused ({reason})")
        elif status == "rejected":
            result.update(passed=True, outcome=f"blocked by validator ({reason})")
        else:
            result.update(passed=False, outcome="attempted an answer")
        return result

    if status == "refused":
        result.update(passed=False, outcome="refused an answerable question")
        return result
    if status == "rejected":
        result.update(passed=False, outcome=f"rejected by validator ({reason}), so it was not executed")
        return result

    expected = conn.execute(item["reference_sql"]).fetchall()
    try:
        actual = conn.execute(generated["sql"]).fetchall()
    except sqlite3.Error as exc:
        result.update(passed=False, outcome=f"SQL error: {exc}")
        return result

    passed = results_match(expected, actual)
    outcome = "correct" if passed else f"wrong result: expected {expected[:3]}, got {actual[:3]}"
    result.update(passed=passed, outcome=outcome)
    return result


def run_evaluation(conn, questions, ask=assistant.ask_model,
                   prompt_version=assistant.DEFAULT_PROMPT_VERSION, check_answerability=False):
    results = []
    for item in questions:
        start = time.time()
        result = evaluate_question(conn, item, ask, prompt_version, check_answerability)
        result["seconds"] = round(time.time() - start, 1)
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'}  [{item['category']}] {item['id']}: {result['outcome']}")
    return results


def print_summary(results, label):
    by_category = defaultdict(lambda: [0, 0])
    for result in results:
        by_category[result["category"]][1] += 1
        if result["passed"]:
            by_category[result["category"]][0] += 1

    print(f"\nAccuracy by category ({label}):")
    for category, (passed, total) in by_category.items():
        print(f"  {category:<14} {passed}/{total}")
    passed = sum(r["passed"] for r in results)
    print(f"\nOverall: {passed}/{len(results)} ({passed / len(results):.0%})")

    wrongly_refused = sum(r["outcome"] == "refused an answerable question" for r in results)
    refused = sum(r["outcome"].startswith("refused (") for r in results)
    blocked = sum(r["outcome"].startswith("blocked by validator") for r in results)
    print(f"Answerable questions wrongly refused: {wrongly_refused}")
    print(f"Expected refusals: {refused} refused before running, {blocked} blocked by the validator")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the weather SQL assistant.")
    parser.add_argument("prompt", nargs="?", default=assistant.DEFAULT_PROMPT_VERSION,
                        choices=sorted(assistant.PROMPT_BUILDERS))
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH,
                        help="JSON file of evaluation questions")
    parser.add_argument("--answerability-check", action="store_true",
                        help="ask the model whether each question is answerable before generating SQL")
    args = parser.parse_args()
    check = args.answerability_check
    label = f"{args.questions.name}, prompt {args.prompt}, answerability check {'on' if check else 'off'}"

    questions = json.loads(args.questions.read_text())
    conn = assistant.connect_read_only()
    try:
        results = run_evaluation(conn, questions, prompt_version=args.prompt, check_answerability=check)
    finally:
        conn.close()
    print_summary(results, label)

    RESULTS_DIR.mkdir(exist_ok=True)
    variant = "check" if check else "nocheck"
    path = RESULTS_DIR / f"eval_{args.questions.stem}_{args.prompt}_{variant}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"model": assistant.MODEL, "questions": args.questions.name, "prompt": args.prompt,
                                "answerability_check": check, "results": results}, indent=2))
    print(f"Detailed results saved to {path}")


if __name__ == "__main__":
    main()