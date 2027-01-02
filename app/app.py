"""Live prototype.  Run: streamlit run app/app.py"""
import copy
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assistant import USAGE, Planner, llm_cost, llm_ready   # noqa: E402

st.set_page_config(page_title="Spend It Right", layout="wide")
st.title("Spend It Right")


@st.cache_resource(show_spinner="Running the three agents...")
def get_planner():
    return Planner()


if "planner" not in st.session_state:
    p = copy.copy(get_planner())
    p.settings = dict(p.settings)
    st.session_state.planner, st.session_state.chat = p, []
planner = st.session_state.planner
if not llm_ready():
    st.warning("No language model is connected, so simple rules are reading your messages.")

with st.sidebar:
    brief = st.text_area("Campaign brief", "Budget gaming headset launch for students. "
                         "Budget ₹10,00,000. Avoid violent or adult content.")
    if st.button("Make plan"):
        st.session_state.chat.append(("assistant", planner.chat(brief)))
message = st.chat_input("Ask or change: cut budget to 6 lakh / why not <creator>")
if message:
    st.session_state.chat += [("user", message), ("assistant", planner.chat(message))]

plan = planner.plan
a, b, c = st.columns(3)
a.metric("Budget (₹)", f"{planner.settings['budget']:,}")
b.metric("Creators", len(plan))
c.metric("Spend (₹)", f"{int(plan.amount.sum()):,}")
for role, text in st.session_state.chat[-6:]:
    st.chat_message(role).text(text)

tabs = st.tabs(["Plan", "Rejected", "Disagreements", "Risk"])
with tabs[0]:
    st.caption("Views are per post. Past posts suggest what may work; they do not prove what will.")
    st.dataframe(plan, hide_index=True)
    st.bar_chart(plan.set_index("channel_title")[
        ["low_per_post", "expected_per_post", "high_per_post"]], stack=False)
    st.write(planner.what_would_change())
    if st.button("Approve plan"):
        plan.to_csv("reports/approved_plan.csv", index=False)
        st.success("Plan approved and saved. This app does not spend money.")
with tabs[1]:
    st.dataframe(planner.rejected(), hide_index=True)
with tabs[2]:
    st.dataframe(planner.decisions, hide_index=True)
with tabs[3]:
    st.text(planner.risk_example())
st.caption(f"First plan {planner.total_seconds:.0f} s, last update {planner.seconds:.2f} s. LLM calls {USAGE['calls']}, "
           f"tokens {USAGE['tokens']}, cost ₹{llm_cost():.2f}")
