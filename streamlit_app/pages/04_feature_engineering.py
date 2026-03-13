"""Page 4 — Feature Engineering deep dive: EntitySet diagram + DFS feature matrix."""

import os
import pathlib
import requests
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

API = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")
DATA_DIR = pathlib.Path(__file__).parents[3] / "data" / "processed"

st.title("Automated Feature Engineering (featuretools DFS)")

# ── Entity Set Diagram ────────────────────────────────────────────────────────
st.subheader("Multi-table Entity Relationships")
st.graphviz_chart("""
digraph G {
    rankdir=LR;
    node [shape=box, style=filled, fillcolor=lightblue, fontsize=12];
    patients    [label="patients\\n(patient_nbr PK)"];
    admissions  [label="admissions\\n(admission_id PK)\\n★ target table"];
    diagnoses   [label="diagnoses\\n(diagnosis_id PK)"];
    medications [label="medications\\n(medication_id PK)"];

    patients    -> admissions  [label=" 1:many\\npatient_nbr"];
    admissions  -> diagnoses   [label=" 1:many\\nadmission_id"];
    admissions  -> medications [label=" 1:many\\nadmission_id"];
}
""")

# ── Table stats ───────────────────────────────────────────────────────────────
st.subheader("Table Statistics")
cols = st.columns(4)
tables = ["patients", "admissions", "diagnoses", "medications"]
for col, name in zip(cols, tables):
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        n = len(pd.read_csv(path))
        col.metric(name.capitalize(), f"{n:,} rows")
    else:
        col.metric(name.capitalize(), "not found")

# ── DFS primitives used ───────────────────────────────────────────────────────
st.subheader("DFS Configuration")
st.code("""
ft.dfs(
    entityset=es,
    target_dataframe_name="admissions",
    agg_primitives=["sum","count","min","max","mean","std",
                    "num_unique","mode","median"],
    trans_primitives=[],
    max_depth=2,
)
""", language="python")

st.info(
    "DFS with `max_depth=2` generates features like:\n"
    "- `COUNT(diagnoses)` — number of diagnoses this admission\n"
    "- `MODE(diagnoses.diagnosis_category)` — most common ICD chapter\n"
    "- `NUM_UNIQUE(medications.drug_name)` — medication diversity\n"
    "- `patients.age`, `patients.race` — demographic pass-through"
)

# ── Selected features ─────────────────────────────────────────────────────────
st.subheader("Selected Features (RF Importance)")

try:
    resp = requests.get(f"{API}/features/importance", params={"method": "rf_builtin", "top_k": 25}, timeout=30)
    if resp.ok:
        importance_data = resp.json()["importances"]
        df_imp = pd.DataFrame(importance_data)

        fig = go.Figure(go.Bar(
            x=df_imp["score"],
            y=df_imp["feature"],
            orientation="h",
            marker_color="steelblue",
        ))
        fig.update_layout(
            title="Top 25 Features by RF Importance",
            xaxis_title="Importance Score",
            height=600,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_imp, use_container_width=True)
    else:
        st.warning(f"API not available ({resp.status_code}). Train the model first.")
except Exception as e:
    st.warning(f"Could not fetch feature importance: {e}")
    st.caption("Start the FastAPI server and ensure training has completed.")
