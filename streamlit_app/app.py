"""Streamlit entry point — multi-page router."""

import streamlit as st

st.set_page_config(
    page_title="ReadmissionIQ",
    page_icon="🏥",
    layout="wide",
)

pages = {
    "Prediction": "pages/01_prediction.py",
    "Global Explanation": "pages/02_global_explanation.py",
    "Local Explanation": "pages/03_local_explanation.py",
    "Feature Engineering": "pages/04_feature_engineering.py",
}

st.sidebar.title("ReadmissionIQ")
st.sidebar.caption("30-day Readmission Risk · XAI Demo")
page = st.sidebar.radio("Navigate", list(pages.keys()))

# Store last prediction in session for cross-page use
if "last_request" not in st.session_state:
    st.session_state["last_request"] = None
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None

exec(open(f"streamlit_app/{pages[page]}").read())
