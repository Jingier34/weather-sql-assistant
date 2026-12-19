# Weather SQL Assistant

![Tests](https://github.com/Jingier34/weather-sql-assistant/actions/workflows/tests.yml/badge.svg)

Ask questions about weather data in plain English. A locally hosted open-source language model translates each question into SQL, the query runs against a read-only database under several safety checks, and the model explains the result in a sentence or two. The data comes from my [weather-pipeline](https://github.com/Jingier34/weather-pipeline) project.

The model is `qwen2.5-coder:3b`, run on a laptop through [Ollama](https://ollama.com), so no paid API is used and no data leaves the machine.

## How It Works

1. **Prompt.** The model receives the database schema, the list of cities, the date range covered by the data, rules for when to refuse, and one worked example.
2. **SQL generation.** The model writes one SQLite query, or replies with a refusal marker.
3. **Date anchoring.** References to the current date (`'now'`, `CURRENT_DATE`) are replaced with the latest date in the data, because the source data lags several days behind today.
4. **Validation.** Only a single read-only `SELECT` statement is allowed. Anything else is rejected without being run.
5. **Execution.** The query runs on a read-only connection, with a five-second time limit and a cap of 100 result rows.
6. **Answer.** Empty or null results are reported as "no data" directly. Otherwise the model writes a short answer using only the query results.
7. **Interface.** A Streamlit app shows the answer, along with the generated SQL and the raw results so users can check it.

## Safety Layers

| Layer | Protects against |
|---|---|
| Read-only database connection | Any query that tries to modify data |
| SQL validator | Data-modifying statements, multiple statements, and system commands, before they reach the database |
| Five-second time limit | Runaway queries, such as unbounded recursion, that are valid SELECT statements |
| 100-row result cap | Queries that return enormous result sets |
| No-data rule | The model inventing an answer when a query finds nothing |
| Refusal instruction in the prompt | Questions about data that does not exist |

The model alone could not be relied on for safety: in evaluation it wrote `DELETE` and `UPDATE` statements even when told to refuse such requests. Every one was stopped by the validator.

## Evaluation

Each question has a reference SQL query instead of a fixed answer. The evaluation runs the generated query and the reference query against the same database and compares their results, ignoring row order, extra columns, and small rounding differences, so it stays valid as new data arrives. Questions that should be refused, about data that does not exist or asking to modify data, count as correct when the system declines or blocks them.

### Development set (18 questions, used to guide changes)

| Configuration | Score |
|---|---|
| Baseline prompt | 10 / 18 |
| Improved prompt (date range, refusal rules, worked example) | 12 / 18 |
| Improved prompt + date anchoring, scoring the whole system | 16 / 18 |
| The above + an answerability check before generating SQL | 14 / 18 |

Between the second and third rows, the evaluation was changed to score the whole system, so data-modification requests blocked by the validator count as refused. That change accounts for two of the four added points; date anchoring accounts for the other two.

The answerability check asks the model whether a question can be answered before writing SQL. It caught a question the system otherwise answered with a made-up measure, but it also refused four answerable questions, so it is off by default.

### Held-out set (16 questions, run once)

Because the development set was used to decide on changes, its score is optimistic. A separate set of 16 new questions, never used to tune the system, was run once with the final configuration:

| Set | Score |
|---|---|
| Development | 16 / 18 (89%) |
| Held-out | 13 / 16 (81%) |

The held-out score is the better estimate of performance on new questions. Both sets are small, so a single question moves the score by about six percentage points.

### Known Limitations

- **Invented measures.** Asked about humidity, the model substituted a temperature column instead of refusing.
- **Inconsistent refusals for unknown cities.** The model refused one city that is not in the data but queried another. In the app, the empty result is reported as "no data" rather than a made-up number.
- **Off-by-one date windows.** "The last 14 days" was sometimes computed as 15 days.
- **Reversed comparisons.** In one question, the model copied the subtraction order from its prompt example, reversing the sign of the answer.
- **Invalid SQL.** The model occasionally writes queries SQLite cannot run, such as nesting one aggregate inside another.

## Design Decisions

- **Code over prompts where possible.** Behaviors the model kept despite instructions, such as using today's date, are enforced in code instead.
- **Model refusals and system refusals are reported separately**, so the evaluation shows which layer stopped each request.
- **No tuning on the held-out set.** Any future change will need a new held-out set to be measured fairly.
- **Testable without a model.** The model is passed in as a function, so the 43 tests use a fake model and an in-memory database and run without Ollama.

## Setup

This project reads the database built by weather-pipeline, expected at `../weather-pipeline/data/weather.db`.

Install Ollama, then download the model:

    ollama pull qwen2.5-coder:3b

Set up the project and start the app:

    git clone https://github.com/Jingier34/weather-sql-assistant.git
    cd weather-sql-assistant
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

## Running the Evaluation

    python evaluate.py                                      # development set
    python evaluate.py --questions holdout_questions.json   # held-out set
    python evaluate.py v1                                   # baseline prompt
    python evaluate.py --answerability-check                # with the answerability check

## Project Structure

| File | Purpose |
|---|---|
| `assistant.py` | Prompts, SQL generation, safety checks, query execution, and answers |
| `app.py` | Streamlit interface |
| `evaluate.py` | Evaluation harness |
| `eval_questions.json` | Development question set |
| `holdout_questions.json` | Held-out question set |
| `explore_sql.py` | Initial exploration script |
| `test_assistant.py`, `test_evaluate.py` | Tests |

## Running Tests

    pytest -v

Tests run automatically on every push via GitHub Actions.