"""Page 2 — Global model explanation: Permutation, PDP, Global Surrogate."""

import os
import requests
import streamlit as st
import plotly.graph_objects as go

API = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

st.title("Global Model Explanation")

tab1, tab2, tab3 = st.tabs(["Permutation Importance", "Partial Dependence Plot", "Global Surrogate"])

# ── Tab 1: Permutation Importance ────────────────────────────────────────────
with tab1:
    st.subheader("Permutation Feature Importance")
    st.caption(
        "For each feature, shuffle its values and measure the increase in log-loss. "
        "Higher E'−E means the model relies heavily on that feature."
    )
    col1, col2 = st.columns([1, 3])
    method = col1.selectbox("Method", ["rf_builtin", "permutation"],
                             format_func=lambda x: "RF Built-in" if x == "rf_builtin" else "Permutation (log-loss)")
    top_k  = col2.slider("Top K features", 5, 25, 10)

    if st.button("Compute Importance"):
        with st.spinner("Computing..."):
            resp = requests.get(f"{API}/features/importance", params={"method": method, "top_k": top_k})
        if resp.ok:
            data = resp.json()["importances"]
            fig = go.Figure(go.Bar(
                x=[d["score"] for d in reversed(data)],
                y=[d["feature"] for d in reversed(data)],
                orientation="h",
                marker_color="steelblue",
            ))
            fig.update_layout(title=f"Top {top_k} Features ({method})", xaxis_title="Importance Score", height=400)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(data, use_container_width=True)
        else:
            st.error(f"API error {resp.status_code}")

# ── Tab 2: Partial Dependence ─────────────────────────────────────────────────
with tab2:
    st.subheader("Partial Dependence Plot")
    st.caption(
        "Shows the marginal effect of one feature on the predicted probability, "
        "averaging over all other features."
    )
    # Fetch feature names
    try:
        names_resp = requests.get(f"{API}/features/names", timeout=10)
        feat_list  = names_resp.json()["feature_names"] if names_resp.ok else []
    except Exception:
        feat_list = []

    feature = st.selectbox("Feature to plot", feat_list)
    num_pts  = st.slider("Grid resolution", 20, 100, 50)

    if st.button("Generate PDP") and feature:
        with st.spinner("Computing PDP..."):
            resp = requests.get(f"{API}/features/pdp/{feature}", params={"num_points": num_pts})
        if resp.ok:
            pdp = resp.json()
            fig = go.Figure(go.Scatter(
                x=pdp["grid_values"],
                y=pdp["pdp_values"],
                mode="lines+markers",
                line=dict(color="steelblue", width=2),
            ))
            fig.update_layout(
                title=f"PDP — {feature}",
                xaxis_title=feature,
                yaxis_title="Average Predicted Probability",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error(f"API error {resp.status_code}: {resp.text}")

# ── Tab 3: Global Surrogate ───────────────────────────────────────────────────
with tab3:
    st.subheader("Global Surrogate (Logistic Regression)")
    st.caption(
        "A logistic regression is trained on the black-box model's predictions. "
        "Its coefficients approximate how the black-box model uses each feature globally."
    )
    base_model = st.selectbox("Black-box model to approximate", ["gradient_boosting", "random_forest"])

    if st.button("Fit Surrogate"):
        with st.spinner("Fitting surrogate..."):
            resp = requests.get(f"{API}/features/surrogate", params={"base_model": base_model})
        if resp.ok:
            data = resp.json()
            st.metric("Surrogate Fidelity (R²)", f"{data['r2_fidelity']:.3f}")
            coefs = data["coefficients"]
            fig = go.Figure(go.Bar(
                x=[d["coefficient"] for d in coefs],
                y=[d["feature"] for d in coefs],
                orientation="h",
                marker_color=["crimson" if d["coefficient"] > 0 else "steelblue" for d in coefs],
            ))
            fig.update_layout(
                title=f"Surrogate Coefficients (approximating {base_model})",
                xaxis_title="Coefficient",
                height=500,
            )
            fig.add_vline(x=0, line_dash="dash", line_color="black")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error(f"API error {resp.status_code}")
