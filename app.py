from contextlib import closing

import pandas as pd
import streamlit as st

import assistant

EXAMPLES = [
    "Which city had the most total precipitation?",
    "What was the coldest daily low temperature in Denver?",
    "List each city with its average daily high temperature.",
]

st.set_page_config(page_title="Weather SQL Assistant")
st.title("Weather SQL Assistant")
st.caption(
    "Ask a question about daily temperatures and precipitation. A local language model writes a "
    "read-only SQL query, runs it, and explains the result. Check the query and results below "
    "each answer, since the model can make mistakes."
)

if not assistant.DB_PATH.exists():
    st.error("No weather database found. Run the weather-pipeline project first.")
    st.stop()

if "question" not in st.session_state:
    st.session_state.question = ""

st.write("Try an example:")
for example in EXAMPLES:
    if st.button(example):
        st.session_state.question = example

question = st.text_input("Your question", key="question")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Writing and running a query..."):
        with closing(assistant.connect_read_only()) as conn:
            result = assistant.answer_question(conn, question.strip())

    if result["status"] == "ok":
        st.success(result["answer"])
    elif result["status"] == "error":
        st.error(result["answer"])
    else:
        st.warning(result["answer"])

    if result["sql"]:
        with st.expander("SQL query"):
            st.code(result["sql"], language="sql")
    # Show the results table only for successful answers, so empty or null results are not displayed
    if result["status"] == "ok":
        with st.expander("Query results"):
            st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]), width="stretch")
            if result["truncated"]:
                st.caption(f"Showing the first {assistant.MAX_RESULT_ROWS} rows.")