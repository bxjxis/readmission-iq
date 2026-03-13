"""Page 3 — Local explanation: SHAP waterfall + LIME side-by-side."""

import os
import requests
import streamlit as st
import plotly.graph_objects as go

API = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

st.title("Local Prediction Explanation")

payload = st.session_state.get("last_request")
prediction = st.session_state.get("last_prediction")

if payload is None:
    st.info("No prediction found. Go to **Prediction** page first, then return here.")
    st.stop()

st.success(
    f"Explaining prediction for the last patient — "
    f"Risk: **{prediction['readmission_probability']:.1%}** ({prediction['risk_tier']})"
)

col_shap, col_lime = st.columns(2)

# ── SHAP ─────────────────────────────────────────────────────────────────────
with col_shap:
    st.subheader("SHAP (TreeSHAP)")
    st.caption("Exact Shapley values computed from the Random Forest model.")

    with st.spinner("Computing SHAP..."):
        resp = requests.post(f"{API}/explain/shap", json=payload, timeout=60)

    if resp.ok:
        shap_data = resp.json()
        sv = shap_data["shap_values"]

        # Waterfall chart
        features = [d["feature"] for d in sv]
        shap_vals = [d["shap"] for d in sv]
        colors = ["crimson" if v > 0 else "steelblue" for v in shap_vals]

        fig = go.Figure(go.Bar(
            x=shap_vals,
            y=features,
            orientation="h",
            marker_color=colors,
        ))
        fig.add_vline(x=0, line_dash="dash", line_color="black")
        fig.update_layout(
            title="SHAP Values",
            xaxis_title="SHAP value (impact on prediction)",
            height=500,
            margin=dict(l=0, r=10, t=40, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.metric("Base probability (model average)", f"{shap_data['base_probability']:.3f}")
        st.metric("Final probability", f"{shap_data['final_probability']:.3f}")
        st.dataframe(
            [{"feature": d["feature"], "input_value": d["value"], "shap": round(d["shap"], 4)}
             for d in sv],
            use_container_width=True,
        )
    else:
        st.error(f"SHAP API error {resp.status_code}")

# ── LIME ─────────────────────────────────────────────────────────────────────
with col_lime:
    st.subheader("LIME")
    st.caption("Local linear approximation around this specific patient.")
    st.warning("Note: LIME uses random sampling — results may vary slightly between runs.")

    with st.spinner("Computing LIME..."):
        resp = requests.post(f"{API}/explain/lime", json=payload, timeout=120)

    if resp.ok:
        lime_data = resp.json()
        expl = lime_data["explanation"]

        fig = go.Figure(go.Bar(
            x=[d["weight"] for d in expl],
            y=[d["feature_condition"] for d in expl],
            orientation="h",
            marker_color=["crimson" if d["weight"] > 0 else "steelblue" for d in expl],
        ))
        fig.add_vline(x=0, line_dash="dash", line_color="black")
        fig.update_layout(
            title="LIME Feature Weights",
            xaxis_title="Weight",
            height=500,
            margin=dict(l=0, r=10, t=40, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.metric("Local model fidelity", f"{lime_data['local_model_score']:.3f}")
        st.metric("Predicted probability (LIME)", f"{lime_data['predicted_probability']:.3f}")
    else:
        st.error(f"LIME API error {resp.status_code}")

# ── SHAP vs LIME comparison ───────────────────────────────────────────────────
if resp.ok:
    st.divider()
    st.subheader("SHAP vs LIME — Top Feature Ranking Comparison")

    shap_resp = requests.post(f"{API}/explain/shap", json=payload, timeout=60)
    lime_resp = requests.post(f"{API}/explain/lime", json=payload, timeout=120)

    if shap_resp.ok and lime_resp.ok:
        shap_feats = [d["feature"] for d in shap_resp.json()["shap_values"][:10]]
        lime_conds = [d["feature_condition"] for d in lime_resp.json()["explanation"][:10]]

        comparison = []
        all_feats = list(dict.fromkeys(shap_feats + lime_conds))
        for feat in all_feats:
            comparison.append({
                "feature": feat,
                "SHAP rank": shap_feats.index(feat) + 1 if feat in shap_feats else "—",
                "LIME rank": lime_conds.index(feat) + 1 if feat in lime_conds else "—",
            })
        st.dataframe(comparison, use_container_width=True)
