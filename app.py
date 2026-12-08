"""TelcoTriage Streamlit app (November Task #5).

Run:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

import agent

st.set_page_config(page_title="TelcoTriage", page_icon="📶", layout="wide")

EXAMPLE_TWEETS = [
    "@VerizonSupport my Fios internet has been down since last night and I work from home. This is the third time this month!!",
    "@VerizonSupport why is my bill $30 higher this month? I didn't change anything on my plan",
    "@VerizonSupport my new iPhone 16 won't activate, it just says SIM not supported",
    "@VerizonSupport moving overseas in January so I won't need my lines anymore, how do I shut them off",
    "@VerizonSupport how do I add a line for my daughter to my Unlimited plan",
]

URGENCY_COLORS = {"High": "#d64545", "Medium": "#e0a100", "Low": "#2e9e6b"}


@st.cache_resource
def warm_up():
    """Load the model once per server, not on every click."""
    agent.load_models()
    return agent.ollama_available()


ollama_up = warm_up()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("TelcoTriage")
    st.caption("Break Through Tech AI Studio · Verizon challenge")
    if ollama_up:
        st.success("LLM: qwen2.5:3b via Ollama")
    else:
        st.warning("Ollama isn't running, so replies use templates. Start it with `ollama serve`.")
    use_llm = st.toggle("Use LLM for replies", value=ollama_up, disabled=not ollama_up)
    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. Clean the tweet with the same steps as training\n"
        "2. TF-IDF + Logistic Regression predicts one of 5 categories\n"
        f"3. Confidence below {agent.CONFIDENCE_THRESHOLD:.0%} goes to a human\n"
        "4. Rule-based urgency score\n"
        "5. Reply and mock ticket"
    )

st.title("📶 TelcoTriage")
st.write("Classify a customer tweet, score its urgency, draft a reply and open a ticket.")

tab_single, tab_batch = st.tabs(["Single tweet", "Batch CSV"])

# ---------------------------------------------------------------------------
# Single tweet
# ---------------------------------------------------------------------------


def show_result(result):
    if result["status"] == "empty":
        st.info(result["response"])
        return

    col1, col2, col3 = st.columns([2, 1, 1])
    col1.markdown(
        f"<div style='font-size:14px;'>Category</div>"
        f"<div style='font-size:32px;font-weight:600;'>{result['label']}</div>",
        unsafe_allow_html=True,
    )
    col2.metric("Confidence", f"{result['confidence']:.0%}")
    color = URGENCY_COLORS[result["urgency"]]
    col3.markdown(
        f"<div style='font-size:14px;'>Urgency</div>"
        f"<div style='font-size:32px;font-weight:600;color:{color};'>{result['urgency']}</div>",
        unsafe_allow_html=True,
    )

    if result["needs_human"]:
        st.warning("Low confidence. This tweet was sent to the human review queue.")

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Suggested reply")
        source = "LLM" if result["response_source"] == "llm" else "Template"
        st.markdown(f"> {result['response']}")
        st.caption(f"Source: {source}")

        st.subheader("Ticket")
        ticket = result["ticket"]
        st.markdown(
            f"**{ticket['ticket_id']}** · {ticket['created_at']}  \n"
            f"**Assigned to:** {ticket['assigned_to']}  \n"
            f"**Summary:** {ticket['summary']}  \n"
            f"**Suggested action:** {ticket['suggested_action']}"
        )

    with right:
        st.subheader("Category scores")
        scores = pd.Series(result["scores"]).sort_values()
        st.bar_chart(scores, horizontal=True)

        st.subheader("Why this urgency")
        if result["urgency_reasons"]:
            for reason in result["urgency_reasons"]:
                st.markdown(f"- {reason}")
        else:
            st.markdown("No urgency signals found.")
        st.caption(f"Urgency score: {result['urgency_score']} (Low 0-1, Medium 2-3, High 4+)")


with tab_single:
    if "tweet_text" not in st.session_state:
        st.session_state.tweet_text = ""

    st.write("Try an example:")
    example_cols = st.columns(len(EXAMPLE_TWEETS))
    for i, example in enumerate(EXAMPLE_TWEETS):
        if example_cols[i].button(f"Example {i + 1}", use_container_width=True):
            st.session_state.tweet_text = example

    tweet = st.text_area("Customer tweet", key="tweet_text", height=100)

    if st.button("Analyze", type="primary"):
        with st.spinner("Analyzing..."):
            result = agent.analyze_tweet(tweet, use_llm=use_llm)
        show_result(result)

# ---------------------------------------------------------------------------
# Batch CSV
# ---------------------------------------------------------------------------

with tab_batch:
    st.write("Upload a CSV with a `text` column (one tweet per row). "
             "If it also has a `label` column, the app reports accuracy.")
    uploaded = st.file_uploader("CSV file", type="csv")
    batch_llm = st.checkbox(
        "Use LLM replies for the batch (slow, a few seconds per tweet)",
        value=False,
        disabled=not ollama_up,
    )

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if agent.find_text_column(df) is None:
            st.error("The CSV needs a column named `text`.")
        elif len(df) == 0:
            st.info("The CSV has no rows.")
        else:
            progress = st.progress(0.0)
            out = agent.run_batch(df, use_llm=batch_llm, on_progress=progress.progress)

            if "correct" in out.columns:
                correct = out["correct"].values
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{correct.mean():.1%}")
                c2.metric("Sent to human", f"{out['needs_human'].mean():.1%}")
                kept = ~out["needs_human"].values
                if kept.sum() > 0:
                    c3.metric("Accuracy when confident", f"{correct[kept].mean():.1%}")

            chart1, chart2 = st.columns(2)
            with chart1:
                st.subheader("Predicted categories")
                st.bar_chart(out["predicted_label"].value_counts())
            with chart2:
                st.subheader("Urgency")
                urgency_counts = out["urgency"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
                st.bar_chart(urgency_counts)

            st.subheader("High-urgency tweets")
            st.dataframe(out[out["urgency"] == "High"], use_container_width=True)

            st.subheader("All results")
            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Download results CSV",
                out.to_csv(index=False).encode(),
                file_name="telcotriage_results.csv",
                mime="text/csv",
            )
