"""Minimal web UI that handles the human-in-the-loop pause.   Run:  streamlit run app.py"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout import config as cfg
from scout.graph import build_graph
from scout.runner import run_until_pause_or_end

st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")


@st.cache_resource
def get_graph():
    # One graph (and one MemorySaver) for the whole server process, so paused threads survive reruns.
    return build_graph()


def ss(key, default=None):
    return st.session_state.setdefault(key, default)


graph = get_graph()
ss("thread_id", None); ss("outcome", None); ss("config", None)

st.title("📊 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief using live job postings.")

app_id, app_key = cfg.adzuna_keys()
if not (app_id and app_key):
    st.error("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set. Add them to .env (see .env.example).")
    st.stop()


def drive(graph_input):
    """Run until the next pause or the end, showing live progress."""
    with st.status("Agent working...", expanded=True) as status:
        outcome = run_until_pause_or_end(
            graph, graph_input, st.session_state.config, on_step=lambda n: status.write(f"✔ {n}")
        )
        status.update(label="Waiting for your input" if outcome.status == "paused" else "Done", state="complete")
    st.session_state.outcome = outcome


with st.sidebar:
    st.header("Hiring request")
    role = st.text_input("Role *", placeholder="e.g. Data Analyst")
    location = st.text_input("Location *", placeholder="e.g. Bangalore")
    seniority = st.selectbox("Seniority", ["", "Junior", "Mid", "Senior", "Lead"])
    work_mode = st.selectbox("Work mode", ["", "Remote", "On-site", "Hybrid"])
    currency = st.text_input("Currency for pay", placeholder="e.g. USD (blank = local)")
    details = st.text_area("Other details", height=70)
    approve_plan = st.checkbox("Let me approve the search plan first", help="Adds a second pause")
    if st.button("Run agent", type="primary", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.config = {"configurable": {"thread_id": st.session_state.thread_id, "user_id": "web-user"},
                                   "recursion_limit": 60}
        request = {"role": role, "location": location, "seniority": seniority or None, "work_mode": work_mode or None,
                   "currency": currency or None, "details": details or None}
        drive({"request": request, "require_plan_approval": approve_plan})

outcome = st.session_state.outcome

if outcome and outcome.status == "paused":
    payload = outcome.interrupt
    if payload["type"] == "clarification":
        st.subheader("I need a bit more information")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(payload["questions"])]
            if st.form_submit_button("Continue"):
                drive(Command(resume=answers))
                st.rerun()
    else:
        st.subheader("Review the search plan")
        st.json(payload["plan"])
        with st.form("plan"):
            feedback = st.text_input("Type 'ok' to approve, or describe changes", value="ok")
            if st.form_submit_button("Submit"):
                drive(Command(resume=feedback))
                st.rerun()

elif outcome and outcome.status == "done":
    state = outcome.state
    st.markdown(state.get("brief_markdown", "_No brief produced._"))
    c1, c2 = st.columns(2)
    c1.download_button("Download JSON", json.dumps(state.get("brief", {}), indent=2), "brief.json", "application/json")
    c2.download_button("Download Markdown", state.get("brief_markdown", ""), "brief.md", "text/markdown")
    with st.expander("Agent trace (nodes executed & API calls)"):
        st.write(" → ".join(outcome.steps))
        st.code("\n".join(state.get("fetch_log", [])) or "(none)")
else:
    st.info("Enter a role and location in the sidebar, then click **Run agent**.")
